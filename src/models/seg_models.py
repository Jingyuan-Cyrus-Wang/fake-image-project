"""Task 2 segmentation models. Every model maps a normalised (N, 3, H, W) batch to logits (N, 1, H, W).

  Model A: U-Net with a ResNet-34 encoder (segmentation_models_pytorch), optionally with the SRM input layer.
  Model B: SegFormer-B2 (Hugging Face transformers; encoder nvidia/mit-b2 pre-trained on ImageNet-1k,
           all-MLP decoder trained from scratch for 1 class). Its logits come at 1/4 resolution and are
           up-sampled bilinearly to the input size.
"""
import torch.nn as nn
import torch.nn.functional as F

from src.models.srm import WithSRM


class SegFormer(nn.Module):
    def __init__(self, encoder, pretrained):
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
        if pretrained:
            self.m = SegformerForSemanticSegmentation.from_pretrained(encoder, num_labels=1)
        else:  # smoke test: tiny random SegFormer, no download
            cfg = SegformerConfig(num_labels=1, depths=[1, 1, 1, 1], hidden_sizes=[16, 32, 40, 64],
                                  decoder_hidden_size=32)
            self.m = SegformerForSemanticSegmentation(cfg)

    def forward(self, x):
        logits = self.m(pixel_values=x).logits
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)


def build_segmenter(mcfg, srm=False):
    if mcfg["arch"] == "unet":
        import segmentation_models_pytorch as smp
        net = smp.Unet(encoder_name=mcfg["encoder"], encoder_weights="imagenet" if mcfg["pretrained"] else None,
                       in_channels=12 if srm else 3, classes=1)
        return WithSRM(net) if srm else net
    if mcfg["arch"] == "segformer":
        if srm:
            raise ValueError("the SRM ablation is only run for the U-Net")
        return SegFormer(mcfg["encoder"], mcfg["pretrained"])
    raise ValueError(mcfg["arch"])
