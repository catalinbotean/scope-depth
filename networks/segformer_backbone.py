"""Frozen SegFormer-B0 backbone for semantic plane gating.

Wraps ``nvidia/segformer-b0-finetuned-cityscapes-512-1024`` from HuggingFace
Transformers. All parameters are permanently frozen — it is a pure feature
extractor. The output is 19-class Cityscapes logits bilinearly upsampled to a
quarter of the input resolution (matching the stride-4 output of the ResNet
encoder so the SemanticPlaneGate sees the same spatial scale as the depth
decoder feature maps).

For offline use, set model_id to a local SegFormer model directory.
"""

from __future__ import absolute_import, division, print_function

import torch
import torch.nn as nn
import torch.nn.functional as F

_DEFAULT_MODEL = "nvidia/segformer-b0-finetuned-cityscapes-512-1024"

_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

NUM_CLASSES = 19  # Cityscapes-19


class SegFormerBackbone(nn.Module):
    """Frozen SegFormer that returns Cityscapes-19 logits at H/4 × W/4.

    Args:
        model_id: HuggingFace model ID **or** path to a local directory
                  containing config.json + pytorch_model.bin.
    """

    def __init__(self, model_id: str = _DEFAULT_MODEL):
        super().__init__()

        try:
            from transformers import SegformerForSemanticSegmentation
        except ImportError as e:
            raise ImportError(
                "The `transformers` package is required for SegFormer:\n"
                "  pip install -r requirements.txt"
            ) from e

        try:
            model = SegformerForSemanticSegmentation.from_pretrained(model_id)
        except OSError:
            # Network unavailable — retry from local cache only
            try:
                model = SegformerForSemanticSegmentation.from_pretrained(
                    model_id, local_files_only=True)
            except OSError as e:
                raise OSError(
                    f"Cannot load SegFormer from '{model_id}'. "
                    "Set model_id to a local SegFormer directory or make the "
                    "model available in the Hugging Face cache."
                ) from e

        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        self.model = model
        self.num_classes = NUM_CLASSES

        self.register_buffer("mean", _IMAGENET_MEAN.clone())
        self.register_buffer("std",  _IMAGENET_STD.clone())

    @torch.no_grad()
    def forward(self, img: torch.Tensor) -> torch.Tensor:
        """
        Args:
            img: (B, 3, H, W) float in [0, 1]

        Returns:
            logits: (B, 19, H//4, W//4)
        """
        H, W = img.shape[-2:]
        img_norm = (img - self.mean) / self.std

        out = self.model(pixel_values=img_norm)
        logits = out.logits  # (B, 19, H/4-ish, W/4-ish)

        target_h, target_w = H // 4, W // 4
        if logits.shape[-2:] != (target_h, target_w):
            logits = F.interpolate(
                logits, size=(target_h, target_w),
                mode="bilinear", align_corners=False,
            )
        return logits
