"""Measure training / inference throughput of every planned model on the current device.

Used once at the start (notebook 00) to scale image size, batch size and epochs in configs/.
Weights are randomly initialised: speed does not depend on weight values, and this avoids
downloading checkpoints just to benchmark. Output: results/env/benchmark.json

  python -m src.benchmark_gpu            # full benchmark (Colab GPU)
  python -m src.benchmark_gpu --quick    # tiny sizes, 2 steps (local smoke test)
"""
import argparse
import json
import os
import platform
import time

import torch
import torch.nn as nn


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def build(name):
    """Return (model, task) for a model name. task = 'cls', 'seg' or 'feat' (frozen feature extractor)."""
    if name == "resnet50":
        import timm
        return timm.create_model("resnet50", pretrained=False, num_classes=1), "cls"
    if name == "efficientnet_b0":
        import timm
        return timm.create_model("efficientnet_b0", pretrained=False, num_classes=1), "cls"
    if name in ("clip_vit_b16", "clip_vit_l14"):
        from transformers import CLIPVisionConfig, CLIPVisionModel
        if name == "clip_vit_b16":
            cfg = CLIPVisionConfig(hidden_size=768, intermediate_size=3072, num_hidden_layers=12,
                                   num_attention_heads=12, patch_size=16, image_size=224)
        else:
            cfg = CLIPVisionConfig(hidden_size=1024, intermediate_size=4096, num_hidden_layers=24,
                                   num_attention_heads=16, patch_size=14, image_size=224)
        return CLIPVisionModel(cfg), "feat"
    if name == "unet_r34":
        import segmentation_models_pytorch as smp
        return smp.Unet("resnet34", encoder_weights=None, classes=1), "seg"
    if name == "segformer_b2":
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
        cfg = SegformerConfig(num_labels=1, depths=[3, 4, 6, 3], hidden_sizes=[64, 128, 320, 512],
                              decoder_hidden_size=768)  # = nvidia/mit-b2 architecture
        return SegformerForSemanticSegmentation(cfg), "seg"
    raise ValueError(name)


def bench(name, size, bs, steps, dev, amp):
    model, task = build(name)
    model.to(dev)
    x = torch.randn(bs, 3, size, size, device=dev)
    use_amp = amp and dev.type == "cuda"
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def forward():
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
            out = model(pixel_values=x) if task == "feat" or name.startswith("segformer") else model(x)
            if task == "feat":
                return out.pooler_output
            if name.startswith("segformer"):
                return out.logits
            return out

    if task == "feat":  # frozen backbone: inference only
        model.eval()
        with torch.no_grad():
            forward(); sync(dev)
            t = time.time()
            for _ in range(steps):
                forward()
            sync(dev)
    else:
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler(enabled=use_amp)
        crit = nn.BCEWithLogitsLoss()

        def step():
            out = forward()
            tgt = torch.zeros_like(out)
            loss = crit(out.float(), tgt)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

        step(); sync(dev)  # warm-up
        t = time.time()
        for _ in range(steps):
            step()
        sync(dev)
    dt = time.time() - t
    res = {"model": name, "mode": "inference" if task == "feat" else "train", "img_size": size,
           "batch": bs, "amp": use_amp, "img_per_s": round(bs * steps / dt, 1),
           "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2)}
    if dev.type == "cuda":
        res["peak_mem_GB"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny sizes for a local smoke test")
    ap.add_argument("--out", default="results/env/benchmark.json")
    args = ap.parse_args()
    dev = pick_device()
    if args.quick:
        plan = [("resnet50", 64, 2), ("efficientnet_b0", 64, 2), ("clip_vit_b16", 224, 1),
                ("unet_r34", 64, 2), ("segformer_b2", 64, 2)]
        steps = 2
    else:
        plan = [("resnet50", 224, 64), ("efficientnet_b0", 224, 64), ("clip_vit_b16", 224, 128),
                ("clip_vit_l14", 224, 64), ("unet_r34", 512, 16), ("segformer_b2", 512, 16)]
        steps = 20
    info = {"device": dev.type, "torch": torch.__version__, "python": platform.python_version()}
    if dev.type == "cuda":
        p = torch.cuda.get_device_properties(0)
        info.update(gpu=p.name, gpu_mem_GB=round(p.total_memory / 1e9, 1))
    print(info)
    results = []
    for name, size, bs in plan:
        try:
            r = bench(name, size, bs, steps, dev, amp=True)
        except Exception as e:  # e.g. out of memory: record it instead of crashing
            r = {"model": name, "img_size": size, "batch": bs, "error": f"{type(e).__name__}: {e}"[:300]}
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        print(r)
        results.append(r)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"info": info, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
