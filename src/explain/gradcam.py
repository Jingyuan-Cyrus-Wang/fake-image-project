"""Grad-CAM (Selvaraju et al., ICCV 2017), implemented from scratch with forward/backward hooks.
No grad-cam library is used.

For a target layer with activations A (C x h x w) and the score y (here: the "fake" logit, or minus the
logit to explain the "real" decision):
    alpha_c = mean over (i, j) of  d y / d A_c(i, j)          (one weight per channel)
    CAM     = ReLU( sum_c alpha_c * A_c )                      (h x w), then up-sampled to the input size
              and scaled to [0, 1] per image.

CLI (Colab, after training):  python -m src.explain.gradcam --run A_genimage
  -> picks the most confident correct and incorrect test predictions from results/task1/preds/<run>/unb_test__none.csv
     and saves results/task1/gradcam_<run>.png
"""
import argparse
import os

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model, layer):
        self.model = model
        self.acts = self.grads = None
        self.h1 = layer.register_forward_hook(self._save_act)

    def _save_act(self, module, inp, out):
        """Keep the layer's output and attach a hook that stores its gradient during backward."""
        self.acts = out
        out.register_hook(self._save_grad)

    def _save_grad(self, grad):
        self.grads = grad

    def __call__(self, x, target="fake"):
        """x: (N, 3, H, W) normalised batch. Returns (cams (N, H, W) in [0, 1], fake probabilities (N,))."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        x = x.clone().requires_grad_(True)  # gradients flow even if early layers were frozen
        logit = self.model(x).squeeze(1)
        score = logit if target == "fake" else -logit
        score.sum().backward()  # each image's score depends only on its own activations
        weights = self.grads.mean(dim=(2, 3), keepdim=True)            # alpha_c
        cam = F.relu((weights * self.acts).sum(dim=1, keepdim=True))    # weighted sum over channels
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
        flat = cam.flatten(1)
        lo, hi = flat.min(1, keepdim=True)[0], flat.max(1, keepdim=True)[0]
        cam = ((flat - lo) / (hi - lo + 1e-8)).view_as(cam)
        return cam.detach(), torch.sigmoid(logit).detach()

    def remove(self):
        self.h1.remove()


def pick_examples(pred, per_case, seed=42):
    """Most confident examples of: real correctly classified, fake correct, false positive, false negative."""
    pred = pred.copy()
    pred["conf"] = (pred.prob - 0.5).abs()
    cases = {"correct: real": (pred.label == 0) & (pred.prob <= 0.5),
             "correct: fake": (pred.label == 1) & (pred.prob > 0.5),
             "wrong: real called fake": (pred.label == 0) & (pred.prob > 0.5),
             "wrong: fake called real": (pred.label == 1) & (pred.prob <= 0.5)}
    out = []
    for name, m in cases.items():
        d = pred[m].sort_values("conf", ascending=False).head(per_case)
        out += [(name, r) for r in d.itertuples()]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task1.yaml")
    ap.add_argument("--run", default=None)
    ap.add_argument("--data-root", default=os.environ.get("DATA_ROOT", "data") + "/raw")
    ap.add_argument("--ckpt-dir", default="checkpoints/task1")
    ap.add_argument("--results", default="results/task1")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    from src.data.transforms import build_transform, denormalize
    from src.models.cls_models import build_classifier, gradcam_layer
    from src.utils import get_device, load_config

    cfg = load_config(args.config, smoke=args.smoke)
    gc = cfg["gradcam"]
    run_name = args.run or gc["run"]
    run = cfg["runs"][run_name]
    device = get_device()
    model = build_classifier(cfg["models"][run["model"]], branches=run.get("branches")).to(device)
    model.load_state_dict(torch.load(os.path.join(args.ckpt_dir, run_name, "best.pt"), map_location=device,
                                     weights_only=False)["model"])
    pred = pd.read_csv(os.path.join(args.results, "preds", run_name, f"{gc['eval_set']}__none.csv"))
    examples = pick_examples(pred, gc["per_case"])
    tf = build_transform(False, run.get("img_size", cfg["crop"]))
    cam = GradCAM(model, gradcam_layer(model))
    n = len(examples)
    fig, ax = plt.subplots(2, n, figsize=(1.9 * n, 4.4))
    ax = np.array(ax).reshape(2, -1)
    for j, (case, r) in enumerate(examples):
        with Image.open(os.path.join(args.data_root, r.path)) as im:
            x = tf(im.convert("RGB")).unsqueeze(0).to(device)
        target = "fake" if r.prob > 0.5 else "real"  # explain the decision the model actually made
        heat, p = cam(x, target)
        img = denormalize(x[0]).permute(1, 2, 0).cpu().numpy()
        ax[0, j].imshow(img)
        ax[1, j].imshow(img)
        ax[1, j].imshow(heat[0].cpu().numpy(), cmap="jet", alpha=0.45, vmin=0, vmax=1)
        ax[0, j].set_title(f"{case}\n{r.generator}, p(fake)={p.item():.2f}", fontsize=6)
        for a in ax[:, j]:
            a.axis("off")
    cam.remove()
    fig.suptitle(f"Grad-CAM ({run_name}, last conv stage): regions that drove the predicted class", fontsize=10)
    out = os.path.join(args.results, f"gradcam_{run_name}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
