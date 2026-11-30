"""Build Task 1 classifiers. All return one logit per image (fake = positive class)."""
import timm

from src.models.dual_branch import DualBranchNet


def build_classifier(model_cfg: dict, branches=None):
    arch = model_cfg["arch"]
    if arch in ("resnet50", "efficientnet_b0"):
        # Model A: ImageNet-pretrained CNN, all layers fine-tuned
        return timm.create_model(arch, pretrained=model_cfg.get("pretrained", True), num_classes=1)
    if arch == "dual_branch":
        # Model C: custom network trained from scratch
        return DualBranchNet(branches or model_cfg.get("branches", ["rgb", "fft"]))
    raise ValueError(arch)


def gradcam_layer(model):
    """Last convolutional stage, used by Grad-CAM."""
    if hasattr(model, "layer4"):  # timm ResNet
        return model.layer4
    if hasattr(model, "rgb") and model.rgb is not None:
        return model.rgb.features[-1]
    raise ValueError("no Grad-CAM layer for this model")
