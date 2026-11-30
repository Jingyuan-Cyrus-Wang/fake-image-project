"""Phase 5: export the champion model of each task to ONNX, check parity with PyTorch, measure latency and size.

  python -m deploy.export_onnx            # Colab, after Phases 3 and 4
  python -m deploy.export_onnx --smoke    # local smoke test on the smoke-test checkpoints

Champion rule (decided before seeing the results, applied automatically from the saved predictions):
  Task 1: highest ROC-AUC on the Unbiased GenImage test split among the all-generator models
          A_genimage (ResNet-50), B_l14_genimage (CLIP ViT-L/14 + linear head), C_genimage (dual-branch).
  Task 2: highest mean pixel-F1 on the CASIA test split among A_unet (U-Net) and B_segformer (SegFormer-B2).
If the champion cannot be exported or fails the parity check, the next candidate is tried and the failure is
recorded in the summary (nothing is hidden).

Model B of Task 1 has no PyTorch checkpoint (its head is a scikit-learn logistic regression). The head is refitted
from the cached CLIP features with the C chosen in Phase 3, checked against the saved Phase 3 predictions, and folded
(with the StandardScaler) into one nn.Linear on top of the CLIP image encoder.

Every exported model takes ONE normalised RGB image (1, 3, S, S) and returns probabilities:
  classifier (1, 1) = P(fake);  segmenter (1, 1, 512, 512) = P(tampered) per pixel.
Outputs: checkpoints/onnx/{task1,task2}.onnx + {task1,task2}.json (preprocessing), results/deploy/export_summary.json
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

from src.data.transforms import CLIP_MEAN, CLIP_STD, IMAGENET_MEAN, IMAGENET_STD, build_transform
from src.utils import get_device, load_config


# ----------------------------------------------------------------------------- wrappers (probability outputs)
class Prob(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return torch.sigmoid(self.net(x))


class CLIPLinear(nn.Module):
    """CLIP image encoder (projected embedding) + folded StandardScaler/LogisticRegression -> P(fake)."""

    def __init__(self, vision, weight, bias):
        super().__init__()
        self.vision = vision
        self.head = nn.Linear(weight.shape[0], 1)
        self.head.weight.data = torch.tensor(weight, dtype=torch.float32)[None]
        self.head.bias.data = torch.tensor([bias], dtype=torch.float32)

    def forward(self, x):
        return torch.sigmoid(self.head(self.vision(pixel_values=x).image_embeds))


# ----------------------------------------------------------------------------- Task 1 candidates
def task1_scores(t1):
    out = {}
    for run in ["A_genimage", "B_l14_genimage", "C_genimage"]:
        f = os.path.join(t1, "preds", run, "unb_test__none.csv")
        if os.path.exists(f):
            from sklearn.metrics import roc_auc_score
            p = pd.read_csv(f)
            out[run] = float(roc_auc_score(p.label, p.prob))
    return out


def build_task1(run, args, cfg1, smoke):
    """-> (model returning P(fake), preprocessing dict, extra info)."""
    if run.startswith("B_"):
        return build_clip_head(args, cfg1, smoke)
    from src.models.cls_models import build_classifier
    r = cfg1["runs"][run]
    net = build_classifier(cfg1["models"][r["model"]], branches=r.get("branches"))
    st = torch.load(os.path.join(args.ckpt1, run, "best.pt"), map_location="cpu", weights_only=False)
    net.load_state_dict(st["model"])
    pre = {"resize_short_side_min": cfg1["crop"], "center_crop": cfg1["crop"], "mean": IMAGENET_MEAN,
           "std": IMAGENET_STD, "norm": "imagenet"}
    return Prob(net).eval(), pre, {"best_epoch": st["epoch"]}


def build_clip_head(args, cfg1, smoke):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from src.clip_probe import load_backbone
    from src.data.splits_task1 import eval_set, train_set
    key, model_id = "clip_l14", cfg1["clip"]["backbones"]["clip_l14"]
    heads = json.load(open(os.path.join(args.t1, "runs", "B_l14_heads.json")))
    c = heads["heads"]["genimage"]["C"]
    fdir = os.path.join(args.features, key)
    x_all = np.load(os.path.join(fdir, "unb_all__none.npy")).astype(np.float32)
    paths = pd.read_csv(os.path.join(fdir, "unb_all__none.paths.csv")).path
    pos = pd.Series(np.arange(len(paths)), index=paths)
    splits = pd.read_csv(args.splits1, low_memory=False)
    unb = splits[splits.dataset == "unbiased_tiny_genimage"]
    tr = train_set(unb, "unb_all", "train", cfg1["seed"])
    tr = tr[tr.path.isin(pos.index)]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000, class_weight="balanced"))
    clf.fit(x_all[pos[tr.path].values], tr.label.values)
    # check the refit against the Phase 3 predictions on the test split
    te = eval_set(unb, "unb_test")
    te = te[te.path.isin(pos.index)]
    saved = pd.read_csv(os.path.join(args.t1, "preds", "B_l14_genimage", "unb_test__none.csv")).set_index("path").prob
    refit = clf.predict_proba(x_all[pos[te.path].values])[:, 1]
    common = te.path.isin(saved.index).values
    refit_diff = float(np.abs(refit[common] - saved.loc[te.path[common]].values).max()) if common.any() else None
    sc, lr = clf[0], clf[1]
    w = lr.coef_[0] / sc.scale_
    b = float(lr.intercept_[0] - (lr.coef_[0] * sc.mean_ / sc.scale_).sum())
    vision = load_backbone(model_id, torch.device("cpu"))
    size = 64 if smoke else cfg1["crop"]
    pre = {"resize_short_side_min": size, "center_crop": size, "mean": CLIP_MEAN, "std": CLIP_STD, "norm": "clip"}
    return CLIPLinear(vision, w, b).eval(), pre, {"C": c, "refit_max_abs_diff_vs_phase3_preds": refit_diff}


# ----------------------------------------------------------------------------- Task 2 candidates
def task2_scores(t2):
    out = {}
    for run in ["A_unet", "B_segformer"]:
        f = os.path.join(t2, "preds", run, "casia_test__summary.json")
        if os.path.exists(f):
            out[run] = json.load(open(f))["mean_f1"]
    return out


def build_task2(run, args, cfg2):
    from src.models.seg_models import build_segmenter
    r = cfg2["runs"][run]
    net = build_segmenter(cfg2["models"][r["model"]], srm=r["srm"])
    st = torch.load(os.path.join(args.ckpt2, run, "best.pt"), map_location="cpu", weights_only=False)
    net.load_state_dict(st["model"])
    pre = {"resize": cfg2["img_size"], "mean": IMAGENET_MEAN, "std": IMAGENET_STD, "norm": "imagenet"}
    return Prob(net).eval(), pre, {"best_epoch": st["epoch"]}


# ----------------------------------------------------------------------------- export, parity, latency
def preprocess(img, pre):
    if "resize" in pre:
        import torchvision.transforms.functional as TF
        img = img.resize((pre["resize"], pre["resize"]), Image.BILINEAR)
        return TF.normalize(TF.to_tensor(img), pre["mean"], pre["std"])[None]
    return build_transform(False, pre["center_crop"], norm=pre["norm"])(img)[None]


def export(model, x, path):
    """Try the classic TorchScript-based exporter first, then the newer dynamo exporter."""
    errors = []
    for stale in (path, path + ".data"):  # a failed earlier candidate may have left weights next to the graph
        if os.path.exists(stale):
            os.remove(stale)
    for dynamo in (False, True):
        try:
            torch.onnx.export(model, (x,), path, input_names=["image"], output_names=["prob"], opset_version=18,
                              dynamo=dynamo)
            return {"exporter": "dynamo" if dynamo else "torchscript"}
        except Exception as e:  # noqa: BLE001 - record and try the other exporter
            errors.append(f"{'dynamo' if dynamo else 'torchscript'}: {type(e).__name__}: {str(e)[:300]}")
    raise RuntimeError(" | ".join(errors))


def median_ms(fn, n=20, warmup=3):
    for _ in range(warmup):
        fn()
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        t.append((time.perf_counter() - t0) * 1000)
    return round(float(np.median(t)), 2)


def check_and_time(model, path, images, pre, device, n_timing):
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    diffs = []
    with torch.no_grad():
        for img in images:
            x = preprocess(img, pre)
            pt = model(x).numpy()
            ox = sess.run(None, {"image": x.numpy()})[0]
            diffs.append(float(np.abs(pt - ox).max()))
    x = preprocess(images[0], pre)
    lat = {"onnxruntime_cpu_ms": median_ms(lambda: sess.run(None, {"image": x.numpy()}), n_timing),
           "pytorch_cpu_ms": None, "pytorch_gpu_fp32_ms": None, "pytorch_gpu_fp16_ms": None}
    with torch.no_grad():
        lat["pytorch_cpu_ms"] = median_ms(lambda: model(x), n_timing)
        if device.type == "cuda":
            m, xg = model.to(device), x.to(device)

            def gpu(amp):
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    m(xg)
                torch.cuda.synchronize()
            lat["pytorch_gpu_fp32_ms"] = median_ms(lambda: gpu(False), n_timing)
            lat["pytorch_gpu_fp16_ms"] = median_ms(lambda: gpu(True), n_timing)
            model.to("cpu")
    import onnx
    size_mb = os.path.getsize(path) / 1e6
    graph = onnx.load(path, load_external_data=False).graph  # count only external weights the graph really uses
    for loc in {e.value for t in graph.initializer if t.data_location == onnx.TensorProto.EXTERNAL
                for e in t.external_data if e.key == "location"}:
        size_mb += os.path.getsize(os.path.join(os.path.dirname(path), loc)) / 1e6
    return {"parity_max_abs_diff": max(diffs), "parity_images": len(images), **lat,
            "onnx_size_MB": round(size_mb, 1), "onnxruntime": ort.__version__,
            "cpu_threads": torch.get_num_threads()}


def export_task(task, ranking, builder, out_dir, images, device, tol, n_timing):
    """Try candidates in ranking order until one exports and passes the parity check."""
    attempts = []
    for run, score in ranking:
        try:
            model, pre, extra = builder(run)
            path = os.path.join(out_dir, f"{task}.onnx")
            x = preprocess(images[0], pre)
            info = export(model, x, path)
            res = check_and_time(model, path, images, pre, device, n_timing)
            ok = res["parity_max_abs_diff"] < tol
            attempts.append({"run": run, "selection_score": score, **info, **extra, **res, "parity_ok": ok})
            print(f"{task}: {run} -> {path}  max|diff| {res['parity_max_abs_diff']:.2e}  ok={ok}", flush=True)
            if ok:
                with open(os.path.join(out_dir, f"{task}.json"), "w") as f:
                    json.dump({"run": run, "preprocess": pre, "output": "probability"}, f, indent=2)
                return {"deployed": run, "attempts": attempts}
        except Exception as e:  # noqa: BLE001 - recorded honestly, then the next candidate is tried
            attempts.append({"run": run, "selection_score": score, "error": f"{type(e).__name__}: {str(e)[:500]}"})
            print(f"{task}: {run} FAILED: {e}", flush=True)
    return {"deployed": None, "attempts": attempts}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t1", default="results/task1")
    ap.add_argument("--t2", default="results/task2")
    ap.add_argument("--ckpt1", default="checkpoints/task1")
    ap.add_argument("--ckpt2", default="checkpoints/task2")
    ap.add_argument("--features", default="features/clip")
    ap.add_argument("--splits1", default="features/splits/task1_splits.csv")
    ap.add_argument("--splits2", default="features/splits/task2_splits.csv")
    ap.add_argument("--data-root", default=os.environ.get("DATA_ROOT", "data") + "/raw")
    ap.add_argument("--out", default="checkpoints/onnx")
    ap.add_argument("--results", default="results/deploy")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg1 = load_config("configs/task1.yaml", smoke=args.smoke)
    from src.train_seg import seg_config
    cfg2 = seg_config("configs/task2.yaml", args.smoke)
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.results, exist_ok=True)
    device = get_device()
    n_timing = 3 if args.smoke else 20

    # parity / latency images: CASIA test and CocoGlide images (any RGB photo works for both tasks)
    sp = pd.read_csv(args.splits2, low_memory=False)
    pick = pd.concat([sp[sp.split == "test"].head(4), sp[sp.dataset == "cocoglide"].head(4)])
    images = []
    for p in pick.path:
        with Image.open(os.path.join(args.data_root, p)) as im:
            images.append(im.convert("RGB"))

    s1, s2 = task1_scores(args.t1), task2_scores(args.t2)
    rank1 = sorted(s1.items(), key=lambda kv: -kv[1])
    rank2 = sorted(s2.items(), key=lambda kv: -kv[1])
    print("Task 1 candidates (test AUC):", rank1)
    print("Task 2 candidates (CASIA test F1):", rank2)
    summary = {"smoke": args.smoke, "device": str(device),
               "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
               "torch": torch.__version__,
               "task1_rule": "max ROC-AUC on unb_test among A_genimage, B_l14_genimage, C_genimage",
               "task2_rule": "max mean pixel-F1 on casia_test among A_unet, B_segformer",
               "task1_scores": s1, "task2_scores": s2}
    summary["task1"] = export_task("task1", rank1, lambda r: build_task1(r, args, cfg1, args.smoke), args.out,
                                   images, device, 1e-3, n_timing)
    summary["task2"] = export_task("task2", rank2, lambda r: build_task2(r, args, cfg2), args.out,
                                   images, device, 1e-3, n_timing)
    with open(os.path.join(args.results, "export_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
