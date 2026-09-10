"""The 2.5D window encoder + per-finding attention-MIL head that the raptor family uses.

Adapted from the public `dreaddevelopment` knee-MRI notebooks (CC0 - "use them for
anything, no attribution required"), which is also why the class name is kept: a
checkpoint written by this code loads into their inference notebook unchanged, and
theirs load into ours (`kernels/infer_raptor*` rely on exactly this definition).

Why this head rather than our own `KneeNet.SlotHead`: each of the twelve findings gets
its own attention weights over the windows, so a cruciate tear visible on two slices and
osteoarthritis spread across many don't have to share one notion of which slices matter.
That design is what the 0.924-0.928 public checkpoints use, and our own slot
cross-attention alternative measured far worse (0.64 vs 0.91 on the gold gate - see
experiments/log.md).

This lives in the package rather than being pasted into each kernel because four
inference/eval kernels already carry byte-identical copies of it; new kernels should
import it from here.
"""

from __future__ import annotations

import timm
import torch
import torch.nn as nn


def build_backbone(arch: str, pretrained: bool = False) -> nn.Module:
    """timm backbone emitting pooled features (num_classes=0), routed correctly per family.

    maxvit/maxxvit/coatnet/coat_/convnext are conv-attention hybrids: no CLS token and no
    interpolatable position embedding, so they must average-pool. The literal substring
    "vit" inside "coatnet"/"maxvit" must NOT send them down the ViT path.
    """
    hybrid = arch.startswith(("maxvit", "maxxvit", "coatnet", "coat_", "convnext"))
    is_vit = (not hybrid) and any(k in arch for k in ("vit", "deit", "dinov2", "eva", "beit"))
    kw = dict(pretrained=pretrained, num_classes=0, in_chans=3)
    if is_vit:
        kw.update(global_pool="token", dynamic_img_size=True)
    else:
        kw.update(global_pool="avg")
    return timm.create_model(arch, **kw)


class RaptorClassifier(nn.Module):
    """Backbone over K windows per study, pooled by a separate attention per finding."""

    def __init__(self, backbone: nn.Module, f_dim: int = 384, n: int = 12, drop: float = 0.2):
        super().__init__()
        self.backbone = backbone
        self.norm = nn.LayerNorm(f_dim)
        self.att = nn.Sequential(
            nn.Linear(f_dim, 256), nn.Tanh(), nn.Dropout(drop), nn.Linear(256, n)
        )
        self.clsW = nn.Parameter(torch.zeros(n, f_dim))
        self.clsb = nn.Parameter(torch.zeros(n))
        nn.init.trunc_normal_(self.clsW, std=0.02)
        self.n = n

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, K, 3, res, res) -> (B, K, f_dim)."""
        b, k = x.shape[:2]
        f = self.backbone(x.flatten(0, 1))
        return f.view(b, k, -1)

    def head(self, feats: torch.Tensor) -> torch.Tensor:
        h = self.norm(feats)
        a = torch.softmax(self.att(h), dim=1)
        pooled = torch.einsum("bkn,bkf->bnf", a, h)
        return (pooled * self.clsW).sum(-1) + self.clsb

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x))


def load_checkpoint(path, device: str = "cpu") -> tuple[RaptorClassifier, int]:
    """Rebuild a model from a raptor-format checkpoint dict, returning (model, res).

    The checkpoint is self-describing (`arch`, `res`, `lab`, `model`), so nothing about
    the architecture has to be guessed or kept in sync by hand - and `pretrained=False`
    means no download, which is what lets a submission kernel run with internet off.
    """
    ck = torch.load(path, map_location="cpu", weights_only=False)
    bb = build_backbone(ck["arch"], pretrained=False)
    model = RaptorClassifier(bb, f_dim=bb.num_features)
    model.load_state_dict(ck["model"], strict=True)
    model.eval().to(device)
    return model, int(ck["res"])
