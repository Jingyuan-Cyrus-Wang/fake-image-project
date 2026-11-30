"""Check the deployed ONNX models end to end on this machine, against the Colab PyTorch predictions.

  .venv/bin/python -m deploy.verify_local            # needs checkpoints/onnx/ (from Drive) and local data/raw/

Uses only images that are (a) on local disk (the smoke-test sample in data/raw/) and (b) in a real test set of the
Colab run, so the saved Colab prediction for the same image exists in results/. For each image the service code
path (deploy.inference: numpy preprocessing + onnxruntime) is compared with the Colab evaluation (PyTorch, GPU,
fp16 autocast for the segmenter):
  Task 1 classifier : P(AI-generated) vs results/task1/preds/<run>/unb_test__none.csv
  Task 2 segmenter  : max of the map (img_score) and tampered fraction (pred_area) vs results/task2/preds/<run>/*.csv
Also measures latency on this machine (all cores, and 1 thread). Output: results/deploy/local_check.json
"""
import argparse
import json
import os
import platform
import time

import numpy as np
import pandas as pd
from PIL import Image

from deploy.inference import Detector


def median_ms(fn, n):
    fn()  # warm-up
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        t.append(1000 * (time.perf_counter() - t0))
    return round(float(np.median(t)), 1)


def local(df, root):
    return df[[os.path.exists(os.path.join(root, p)) for p in df.path]].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="checkpoints/onnx")
    ap.add_argument("--data-root", default="data/raw")
    ap.add_argument("--out", default="results/deploy/local_check.json")
    ap.add_argument("--n-timing", type=int, default=10)
    args = ap.parse_args()

    det = Detector(args.models)
    c_run, s_run = det.classifier.run_name, det.segmenter.run_name
    out = {"models": det.info(), "machine": f"{platform.system()} {platform.machine()}, {os.cpu_count()} CPUs",
           "note": "images = local smoke-test sample that is also in the Colab test sets; not an evaluation"}

    # ---------------------------------------------------------------- Task 1
    t1 = local(pd.read_csv(f"results/task1/preds/{c_run}/unb_test__none.csv"), args.data_root)
    p = np.array([det.fake_probability(Image.open(os.path.join(args.data_root, f)).convert("RGB")) for f in t1.path])
    d = np.abs(p - t1.prob.values)
    out["task1"] = {"n": len(t1), "n_fake": int(t1.label.sum()),
                    "max_abs_diff_vs_colab": float(d.max()), "mean_abs_diff_vs_colab": float(d.mean()),
                    "same_decision_at_0.5": float(((p >= 0.5) == (t1.prob.values >= 0.5)).mean()),
                    "accuracy_local": float(((p >= 0.5) == (t1.label.values == 1)).mean())}

    # ---------------------------------------------------------------- Task 2
    rows = []
    for s in ["casia_test", "cocoglide"]:
        t2 = local(pd.read_csv(f"results/task2/preds/{s_run}/{s}.csv"), args.data_root)
        for r in t2.itertuples():
            m = det.tamper_map(Image.open(os.path.join(args.data_root, r.path)).convert("RGB"))
            rows.append({"set": s, "label": r.label, "img_score_local": float(m.max()), "img_score_colab": r.img_score,
                         "pred_area_local": float((m >= 0.5).mean()), "pred_area_colab": r.pred_area})
    t2 = pd.DataFrame(rows)
    ds, da = (t2.img_score_local - t2.img_score_colab).abs(), (t2.pred_area_local - t2.pred_area_colab).abs()
    out["task2"] = {"n": len(t2), "n_by_set": t2.groupby("set").size().to_dict(),
                    "img_score_max_abs_diff": float(ds.max()), "img_score_mean_abs_diff": float(ds.mean()),
                    "pred_area_max_abs_diff": float(da.max()), "pred_area_mean_abs_diff": float(da.mean())}

    # ---------------------------------------------------------------- latency on this machine
    img_c = Image.open(os.path.join(args.data_root, t1.path[0])).convert("RGB")
    casia = local(pd.read_csv(f"results/task2/preds/{s_run}/casia_test.csv"), args.data_root)
    img_s = Image.open(os.path.join(args.data_root, casia.path[0])).convert("RGB")
    lat = {}
    for threads in (0, 1):
        dt = Detector(args.models, threads)
        key = "all_cores" if threads == 0 else "1_thread"
        lat[key] = {"classifier_ms": median_ms(lambda: dt.fake_probability(img_c), args.n_timing),
                    "segmenter_ms": median_ms(lambda: dt.tamper_map(img_s), args.n_timing),
                    "classifier_image_size": list(img_c.size), "segmenter_image_size": list(img_s.size)}
    out["latency_onnxruntime_cpu"] = lat

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
