"""Frozen CLIP feature extractor.

Wraps `openai/clip-vit-base-patch32` from HuggingFace transformers, providing
batched image and text embedding routines. The model is frozen — we only use it
as a deterministic semantic mapping from raw modality to a 512-D feature space.

Why CLIP for both modalities:
    The whole point of this LSMA demo is that two users on the same resource
    block are separated *only* by semantic content. Mapping image and text into
    a single vector space (CLIP) makes the multi-user mixture meaningful:
    similar concepts produce similar vectors regardless of source modality.
"""
from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


class FrozenCLIP(nn.Module):
    """Image and text feature extractor on top of HuggingFace CLIP."""

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32",
                 device: torch.device | str = "cpu"):
        super().__init__()
        self.model: CLIPModel = CLIPModel.from_pretrained(model_name)
        self.processor: CLIPProcessor = CLIPProcessor.from_pretrained(model_name)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.device = torch.device(device)
        self.model.to(self.device)
        self.feat_dim = self.model.config.projection_dim  # 512 for ViT-B/32

    @torch.no_grad()
    def encode_images(self, images: Iterable[Image.Image]) -> torch.Tensor:
        """images: iterable of PIL.Image -> (B, 512) feature tensor on self.device."""
        inputs = self.processor(images=list(images), return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        feats = self.model.get_image_features(pixel_values=pixel_values)
        return feats  # already projection_dim

    @torch.no_grad()
    def encode_texts(self, texts: list[str]) -> torch.Tensor:
        """texts: list[str] -> (B, 512) feature tensor on self.device."""
        inputs = self.processor(text=texts, return_tensors="pt",
                                padding=True, truncation=True, max_length=77)
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)
        feats = self.model.get_text_features(input_ids=input_ids,
                                             attention_mask=attention_mask)
        return feats
