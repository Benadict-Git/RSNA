"""Model: a shared 2D image backbone reads every slice of every slot, slices are
mean-pooled to one feature vector per slot, a learned per-slot embedding is added, and 12
learned finding-queries cross-attend over the slot vectors to produce 12 logits.

This is our own implementation of the pattern used by the strongest public reference
notebook (mattiaangeli/bend-the-knee-to-dinov3-ensembled) - a DINOv2/v3 encoder with a
per-series slot embedding and a multi-query cross-attention pooling head - written from
scratch against timm, not copied from that notebook.
"""

from __future__ import annotations

import timm
import torch
import torch.nn as nn

from rsna.dicom.slots import N_SLOT
from rsna.labels.targets import TARGETS

N_TARGETS = len(TARGETS)


class SlotHead(nn.Module):
    """12 learned queries cross-attend over the N_SLOT slot feature vectors."""

    def __init__(self, dim: int, hidden: int = 256, n_heads: int = 4, p: float = 0.2):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU())
        self.slot_emb = nn.Parameter(torch.randn(N_SLOT, hidden) * 0.02)
        self.query = nn.Parameter(torch.randn(N_TARGETS, hidden) * 0.02)
        self.attn = nn.MultiheadAttention(hidden, n_heads, dropout=p, batch_first=True)
        self.drop = nn.Dropout(p)
        self.out = nn.Linear(hidden, 1)

    def forward(self, slot_feats: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """slot_feats: (B, N_SLOT, dim); mask: (B, N_SLOT) in {0,1}. Returns (B, N_TARGETS)."""
        B = slot_feats.shape[0]
        kv = self.proj(slot_feats) + self.slot_emb.unsqueeze(0)
        q = self.query.unsqueeze(0).expand(B, -1, -1)
        key_padding_mask = mask < 0.5  # True = ignore
        # A study missing every slot would make MultiheadAttention emit NaNs (an
        # all-True padding mask leaves no key to attend to) - fall back to attending
        # everywhere for those rows; their output is meaningless but finite, and it
        # never happens in practice since every study has at least one series.
        all_masked = key_padding_mask.all(dim=1)
        if all_masked.any():
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[all_masked] = False
        pooled, _ = self.attn(q, kv, kv, key_padding_mask=key_padding_mask)
        pooled = self.drop(pooled)
        return self.out(pooled).squeeze(-1)


class KneeNet(nn.Module):
    def __init__(self, backbone_name: str, unfreeze_last: int = 2, hidden: int = 256, pretrained: bool = True):
        super().__init__()
        # dynamic_img_size lets a patch14 ViT (native 518px) run at our smaller IMG_SIZE by
        # interpolating its position embeddings, instead of requiring the native resolution.
        # pretrained=False at inference time: the fine-tuned checkpoint's state_dict already
        # has every backbone weight, so no internet access is needed to rebuild the model
        # (the final submission kernel runs with internet off).
        # Only ViT-style backbones accept dynamic_img_size - a CNN like resnet18 (used by
        # kernels/smoke_test for a fast CPU check) raises TypeError on it, so fall back.
        try:
            self.backbone = timm.create_model(
                backbone_name, pretrained=pretrained, num_classes=0, dynamic_img_size=True
            )
        except TypeError:
            self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        dim = self.backbone.num_features
        for p in self.backbone.parameters():
            p.requires_grad = False
        # timm ViT backbones expose `.blocks`; unfreeze the last few for fine-tuning.
        blocks = getattr(self.backbone, "blocks", None)
        if blocks is not None and unfreeze_last > 0:
            for blk in blocks[-unfreeze_last:]:
                for p in blk.parameters():
                    p.requires_grad = True
        self.head = SlotHead(dim, hidden=hidden)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def encode_slices(self, imgs: torch.Tensor) -> torch.Tensor:
        """imgs: (B, N_SLOT, n_slices, H, W) single-channel in [0,1] -> (B, N_SLOT, dim)
        mean-pooled over slices, with the grayscale image replicated to 3 channels and
        ImageNet-normalized for the pretrained backbone."""
        B, S, N, H, W = imgs.shape
        x = imgs.reshape(B * S * N, 1, H, W).expand(-1, 3, -1, -1)
        x = (x - self.mean) / self.std
        feats = self.backbone(x)  # (B*S*N, dim)
        feats = feats.reshape(B, S, N, -1).mean(dim=2)  # mean-pool slices -> (B, S, dim)
        return feats

    def forward(self, imgs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        slot_feats = self.encode_slices(imgs)
        return self.head(slot_feats, mask)
