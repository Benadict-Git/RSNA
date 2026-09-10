"""Gold-set validation of two more dreaddevelopment/raptor-knee-* checkpoints beyond the
`widedense` one we already validated (public LB 0.924, gold-58 0.9127 - see
kernels/eval_gold_ensemble). Their dataset descriptions report:

- `raptor-knee-maxspan` (raptor_ft_coatnet_v5_full_swa.pt): 0.928 public LB alone (best
  of the family), same 5-slot/64-slice layout as widedense but a wider per-series span
  (2-98% vs 6-94%) and full window coverage (62 windows vs 42).
- `raptor-knee-native384dense` (raptor_ft_coatnet_v10_full.pt): same geometry as
  maxspan, stored at native 384px. No LB score yet, but the dataset states it scores
  **0.9174 on the 58 gold studies** - the exact same 58 studies and metric this kernel
  uses, so that number is a direct, independent cross-check on whether the span/k_eval
  reconstruction below (not given explicitly in either dataset's description, inferred
  from "widening the slice span... 64 slices... every window position a 64-slice volume
  holds") is actually correct, before trusting it enough to spend a submission on it.

No manifest/fingerprint ships with either dataset (unlike the pilkwang panel we declined
to touch), so this gold gate is the only correctness check available - same reasoning as
kernels/eval_gold_ensemble, applied to a config guess instead of an unknown architecture.
"""

from __future__ import annotations

import gc
import glob
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def _bootstrap_find_src() -> Path:
    direct = Path("/kaggle/input/rsna-knee-src")
    if (direct / "rsna").exists():
        return direct
    base = Path("/kaggle/input")
    frontier = [base]
    for _ in range(6):
        next_frontier = []
        for d in frontier:
            if not d.is_dir():
                continue
            if (d / "rsna").exists():
                return d
            next_frontier.extend(p for p in d.iterdir() if p.is_dir())
        frontier = next_frontier
    raise FileNotFoundError("could not find the rsna-knee-src dataset under /kaggle/input")


SRC_ROOT = _bootstrap_find_src()
sys.path.insert(0, str(SRC_ROOT))
from rsna.eval.gold import load_gold  # noqa: E402
from rsna.eval.metric import bootstrap_mean_auc  # noqa: E402
from rsna.kaggle_env import find_dir, pick_device  # noqa: E402
from rsna.labels.targets import ID_COL, TARGETS  # noqa: E402

COMP_ROOT = find_dir([Path("/kaggle/input/rsna-knee-abnormality-detection")], "train.csv")
DEVICE = pick_device()
log(f"comp={COMP_ROOT} device={DEVICE}")

gold = load_gold(COMP_ROOT / "train.csv")
gold_studies = list(gold.index)
train_series = pd.read_csv(COMP_ROOT / "train_series.csv")
SER = {k: v.to_dict("records") for k, v in train_series.groupby(ID_COL)}
log(f"gold studies: {len(gold_studies)}")

# ============================================================================
# raptor model + preprocessing (see kernels/infer_raptor/infer.py for provenance/licence)
# ============================================================================
CROP_MM = 140.0
IMG = 336
SLOTS_R = [("Sagittal", 1, 18), ("Sagittal", 0, 14), ("Coronal", 1, 12),
           ("Coronal", 0, 8), ("Axial", -1, 12)]
MAXS = sum(s[2] for s in SLOTS_R)
LAB = TARGETS
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

ARMS = [
    {"name": "widedense", "file": "raptor_ft_coatnet_v4_full.pt", "span": (0.06, 0.94), "k_eval": 42},
    {"name": "maxspan", "file": "raptor_ft_coatnet_v5_full_swa.pt", "span": (0.02, 0.98), "k_eval": 62},
    {"name": "native384dense", "file": "raptor_ft_coatnet_v10_full.pt", "span": (0.02, 0.98), "k_eval": 62},
]


def build_backbone(arch, pretrained=False):
    import timm
    hybrid = arch.startswith(("maxvit", "maxxvit", "coatnet", "coat_", "convnext"))
    is_vit = (not hybrid) and any(k in arch for k in ("vit", "deit", "dinov2", "eva", "beit"))
    kw = dict(pretrained=pretrained, num_classes=0, in_chans=3)
    if is_vit:
        kw.update(global_pool="token", dynamic_img_size=True)
    else:
        kw.update(global_pool="avg")
    return timm.create_model(arch, **kw)


class RaptorClassifier(nn.Module):
    def __init__(self, backbone, F_dim=768, n=12, drop=0.2):
        super().__init__()
        self.backbone = backbone
        self.norm = nn.LayerNorm(F_dim)
        self.att = nn.Sequential(nn.Linear(F_dim, 256), nn.Tanh(), nn.Dropout(drop), nn.Linear(256, n))
        self.clsW = nn.Parameter(torch.zeros(n, F_dim))
        self.clsb = nn.Parameter(torch.zeros(n))
        nn.init.trunc_normal_(self.clsW, std=0.02)
        self.n = n

    def encode(self, x):
        B, K = x.shape[:2]
        f = self.backbone(x.flatten(0, 1))
        return f.view(B, K, -1)

    def head(self, feats):
        h = self.norm(feats)
        a = torch.softmax(self.att(h), dim=1)
        pooled = torch.einsum("bkn,bkf->bnf", a, h)
        return (pooled * self.clsW).sum(-1) + self.clsb

    def forward(self, x):
        return self.head(self.encode(x))


def find_weight_file(fname):
    for d in sorted(glob.glob("/kaggle/input/*/")):
        if "competition" in d.lower() or "rsna-knee-src" in d.lower():
            continue
        hits = glob.glob(str(Path(d) / "**" / fname), recursive=True)
        if hits:
            return hits[0]
    raise RuntimeError(f"{fname} not found under /kaggle/input")


def _eval_centers(mask, D, k):
    valid = np.where(mask > 0)[0]
    if len(valid) < 3:
        valid = np.arange(min(3, D))
    lo, hi = int(valid.min()), int(valid.max())
    cs = [c for c in range(lo + 1, hi) if c - 1 >= lo and c + 1 <= hi]
    if not cs:
        cs = [max(1, min((lo + hi) // 2, D - 2))]
    idx = np.linspace(0, len(cs) - 1, k).round().astype(int)
    return [cs[i] for i in idx]


def eval_windows(vol, mask, k, res):
    D = vol.shape[0]
    cs = _eval_centers(mask, D, k)
    wins = np.empty((len(cs), 3, res, res), np.float32)
    for j, c in enumerate(cs):
        c = max(1, min(c, D - 2))
        tri = np.stack([vol[c - 1], vol[c], vol[c + 1]], 0).astype(np.float32) / 255.0
        t = torch.from_numpy(tri)
        if t.shape[-1] != res:
            t = F.interpolate(t[None], size=(res, res), mode="bilinear", align_corners=False)[0]
        wins[j] = t.numpy()
    x = torch.from_numpy(wins)
    return (x - _MEAN) / _STD


@torch.no_grad()
def infer_probs(model, xwins, device):
    x = xwins.unsqueeze(0).to(device)
    if device != "cpu" and str(device).startswith("cuda"):
        try:
            with torch.autocast("cuda", dtype=torch.float16):
                o = torch.sigmoid(model(x).float())
            return o[0].cpu().numpy()
        except RuntimeError:
            torch.cuda.empty_cache()
    o = torch.sigmoid(model(x).float())
    return o[0].cpu().numpy()


def _make_reader():
    import pydicom
    import cv2
    from pydicom.pixel_data_handlers.util import apply_modality_lut

    def order_and_meta(sdir):
        fs = glob.glob(sdir + "/*.dcm")
        recs, ps_list = [], []
        for f in fs:
            try:
                h = pydicom.dcmread(f, stop_before_pixels=True)
                iop = getattr(h, "ImageOrientationPatient", None)
                ipp = getattr(h, "ImagePositionPatient", None)
                if iop is not None and ipp is not None and len(iop) == 6:
                    r = np.array(iop[:3], float)
                    c = np.array(iop[3:], float)
                    n = np.cross(r, c)
                    pos = float(np.dot(np.array(ipp, float), n))
                else:
                    pos = float(getattr(h, "InstanceNumber", 0) or 0)
                ps = getattr(h, "PixelSpacing", None)
                ps = float(ps[0]) if ps is not None else 0.5
                ps_list.append(ps)
                recs.append((pos, f, ps))
            except Exception:
                recs.append((0.0, f, 0.5))
        recs.sort(key=lambda x: x[0])
        med_ps = float(np.median(ps_list)) if ps_list else 0.5
        return [(f, ps) for _, f, ps in recs], med_ps

    def read_px(f):
        d = pydicom.dcmread(f)
        a = apply_modality_lut(d.pixel_array, d).astype(np.float32)
        if str(getattr(d, "PhotometricInterpretation", "")) == "MONOCHROME1":
            a = a.max() - a
        return a

    def mm_crop_resize(a, ps):
        h, w = a.shape
        cpx = int(round(CROP_MM / max(ps, 1e-3)))
        cpx = min(cpx, min(h, w))
        y0, x0 = (h - cpx) // 2, (w - cpx) // 2
        a = a[y0:y0 + cpx, x0:x0 + cpx]
        return cv2.resize(a, (IMG, IMG), interpolation=cv2.INTER_AREA)

    return order_and_meta, read_px, mm_crop_resize


def _pick_series_for_slot(rows, plane, fluid, used):
    cands = [r for r in rows if r["Anatomical_Plane"] == plane and r["SeriesInstanceUID"] not in used]
    if fluid in (0, 1):
        pref = [r for r in cands if int(r.get("Fluid_Sensitive", 0) or 0) == fluid]
        if pref:
            return pref[0]
    return cands[0] if cands else None


def build_study(sid, ser_records, sdir_root, reader, span):
    order_and_meta, read_px, mm_crop_resize = reader
    span_lo, span_hi = span
    rows = ser_records.get(sid, [])
    vol = np.zeros((MAXS, IMG, IMG), np.uint8)
    idx = 0
    used = set()
    for plane, fluid, k in SLOTS_R:
        r = _pick_series_for_slot(rows, plane, fluid, used)
        if r is None:
            idx += k
            continue
        used.add(r["SeriesInstanceUID"])
        files, med_ps = order_and_meta(f"{sdir_root}/{sid}/{r['SeriesInstanceUID']}")
        if not files:
            idx += k
            continue
        n = len(files)
        lo, hi = int(n * span_lo), int(n * span_hi) - 1
        hi = max(hi, lo)
        picks = np.linspace(lo, hi, k).round().astype(int) if n > 1 else [0] * k
        arrs, pss = [], []
        for p in picks:
            fp, ps = files[min(p, n - 1)]
            try:
                arrs.append(read_px(fp))
                pss.append(ps)
            except Exception:
                arrs.append(None)
                pss.append(med_ps)
        valid = [a for a in arrs if a is not None]
        if valid:
            allpx = np.concatenate([a.ravel() for a in valid])
            loq, hiq = np.percentile(allpx, [2.0, 98.0])
        else:
            loq, hiq = 0.0, 1.0
        for a, ps in zip(arrs, pss):
            if idx >= MAXS:
                break
            if a is None:
                idx += 1
                continue
            aw = np.clip((a - loq) / (hiq - loq + 1e-6), 0, 1)
            aw = mm_crop_resize(aw, ps if ps > 0 else med_ps)
            vol[idx] = (aw * 255).astype(np.uint8)
            idx += 1
        if idx >= MAXS:
            break
    mask = (vol.reshape(MAXS, -1).sum(1) > 0).astype(np.uint8)
    return vol, mask


reader = _make_reader()
arm_probs = {}
for arm in ARMS:
    wp = find_weight_file(arm["file"])
    ck = torch.load(wp, map_location="cpu", weights_only=False)
    bb = build_backbone(ck["arch"], pretrained=False)
    model = RaptorClassifier(bb, F_dim=bb.num_features)
    model.load_state_dict(ck["model"], strict=True)
    model.eval().to(DEVICE)
    res = int(ck["res"])
    del ck
    gc.collect()
    log(f"[{arm['name']}] loaded from {wp} | res={res} | span={arm['span']} | k_eval={arm['k_eval']}")

    preds = np.full((len(gold_studies), len(LAB)), 0.5, np.float32)
    for i, sid in enumerate(gold_studies):
        try:
            vol, mask = build_study(sid, SER, str(COMP_ROOT / "train_series"), reader, arm["span"])
            xw = eval_windows(vol, mask, k=arm["k_eval"], res=res)
            preds[i] = infer_probs(model, xw, DEVICE)
        except Exception as e:
            log(f"  [{arm['name']}] study {i} {sid[:16]} FALLBACK ({type(e).__name__}: {e})")
        if (i + 1) % 20 == 0 or i + 1 == len(gold_studies):
            log(f"  [{arm['name']}] {i + 1}/{len(gold_studies)}")
    arm_probs[arm["name"]] = pd.DataFrame(preds, columns=LAB, index=gold_studies)
    del model
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

log("\n=== gold-set results, n=%d studies ===" % len(gold_studies))
for name, pred in arm_probs.items():
    point, lo, hi = bootstrap_mean_auc(gold, pred)
    log(f"{name:16s} alone       mean_auc={point:.4f} (95% CI [{lo:.3f}, {hi:.3f}])")
log("(native384dense's own dataset description claims 0.9174 on this exact 58-study "
    "gate - compare above to sanity-check the span/k_eval reconstruction)")

ranks = {name: p[TARGETS].rank(pct=True) for name, p in arm_probs.items()}
names = list(ranks)
for r in range(2, len(names) + 1):
    from itertools import combinations
    for combo in combinations(names, r):
        blend = sum(ranks[n] for n in combo) / len(combo)
        point, lo, hi = bootstrap_mean_auc(gold, blend)
        log(f"blend {'+'.join(combo):40s} mean_auc={point:.4f} (95% CI [{lo:.3f}, {hi:.3f}])")

# Weight sweep on the winning pair - equal weight (0.50) was assumed, not tuned. Cheap to
# check since it only needs the already-computed ranks, no extra inference.
if "maxspan" in ranks and "native384dense" in ranks:
    log("\n=== weight sweep: maxspan vs native384dense ===")
    for w in (0.3, 0.4, 0.5, 0.6, 0.7):
        blend = w * ranks["maxspan"] + (1 - w) * ranks["native384dense"]
        point, lo, hi = bootstrap_mean_auc(gold, blend)
        log(f"w_maxspan={w:.1f}  mean_auc={point:.4f} (95% CI [{lo:.3f}, {hi:.3f}])")

# Save raw per-study probabilities so a future run can sweep blends without re-inferring.
for name, pred in arm_probs.items():
    pred.to_csv(f"gold_preds_{name}.csv", index_label=ID_COL)
log("saved gold_preds_<arm>.csv for each arm")

log("DONE")
