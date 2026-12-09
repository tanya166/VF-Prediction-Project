"""
vf_core.py  (v2) — one shared module for every section and every backbone.

Import it at the top of the notebook:   from vf_core import *
Every notebook (ResNet50 / DenseNet201 / EfficientNetB3 / MobileNetV3L) uses
the SAME file, so a bug is fixed once, not 24 times.

What is fixed here (numbers match the issue list):
  #1  targets are only columns literally named VF<number>, sorted numerically
  #2  blind spots VF21/VF32 dropped, all 59 real points kept (asserted)
  #3  patient-level split with its OWN seeded generator -> identical split in
      every section and every notebook
  #4  train / val / test; val = early stopping + ensemble alpha, test = report
  #5  loss ignores masked points
  #6  masked Huber loss (delta = 2 dB)
  #7  baselines: mean map + clinical-only ridge, scored on the same test set
  #8  no random horizontal flip; OS images (and their masks) mirrored to OD
  #11 non-blind-spot -1 handled by an explicit policy (see MINUS_ONE_POLICY)
  #12/#13 no colour jitter; small rotation/scale applied IDENTICALLY to image
      and OD/OC masks (the old code flipped the image but not the masks)
  #14 separate learning rates for backbone and head
  #17 all seeds + DataLoader worker seeds fixed
  +   annotation / image coverage is checked and the run stops if anything is missing
  +   forbidden clinical inputs (future-derived progression labels) are blocked
  +   bootstrap CI resampled over PATIENTS, plus % of points within +/-3 dB
"""

from __future__ import annotations

import json
import os
import random
import shutil
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset

# ============================================================== constants
BLIND_SPOT_COLS = ["VF21", "VF32"]      # physiological blind spot, -1 for everyone
NUM_POINTS = 59                         # 61 - 2
SPLIT_SEED = 1337                       # the split never changes
IMAGE_COL = "CorrespondenceImage"
SUBJECT_COL = "SUBJECT NUMBER"
EYE_COLS = ("SUBJECT NUMBER", "Laterality")
HUBER_DELTA = 2.0

# GRAPE paper (Sci Data 2023, p.3): a black square on the Octopus printout means
# the eye could NOT see even the brightest stimulus, and it was stored as -1.
# That is real, severe damage (about 0 dB), not a missing value.
#   "zero" -> recode to 0 dB and train/evaluate on it   (default, clinically correct)
#   "mask" -> ignore those points                        (sensitivity analysis only;
#             it deletes the most damaged points and makes results look better)
MINUS_ONE_POLICY = "zero"

# Columns that must NEVER be model inputs:
#   PLR2 / PLR3 / MD are progression labels computed from the WHOLE future VF series;
#   TOTAL VISITS is also only known after follow-up ends.
FORBIDDEN_INPUTS = {"PLR2", "PLR3", "MD", "TOTAL VISITS", "Unnamed: 0"}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ============================================================== seeds
def set_all_seeds(seed: int = 42):
    """Model-init / batch-order seed. Separate from SPLIT_SEED on purpose."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def _seed_worker(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s + worker_id)
    random.seed(s + worker_id)


# ============================================================== Colab data setup
def copy_dataset_to_local(src_root: str, dst_root: str = "/content/data") -> str:
    """Reading 631 images from Google Drive every epoch is very slow.
    Copy the folders once to the Colab VM and train from there."""
    if not os.path.isdir(src_root):
        raise FileNotFoundError(
            f"{src_root} not found.\n"
            "If the folder is under 'Shared with me', open Google Drive, right-click the "
            "'Glucoma dataset' folder -> Organise -> Add shortcut -> My Drive, then re-mount."
        )
    os.makedirs(dst_root, exist_ok=True)
    for name in ["ROI images", "CFPs", "json"]:
        s, d = os.path.join(src_root, name), os.path.join(dst_root, name)
        if os.path.isdir(s) and not os.path.isdir(d):
            print(f"[COPY] {name} ...")
            shutil.copytree(s, d)
    for f in os.listdir(src_root):
        if f.endswith(".csv"):
            shutil.copy(os.path.join(src_root, f), os.path.join(dst_root, f))
    print(f"[COPY] done -> {dst_root}: {sorted(os.listdir(dst_root))}")
    return dst_root


# ============================================================== loading
def vf_columns(columns: Sequence[str]) -> List[str]:
    """#1 + #2: only VF<number>, numeric order, blind spots removed, exactly 59."""
    vf = [c for c in columns if c.startswith("VF") and c[2:].isdigit()]
    vf.sort(key=lambda c: int(c[2:]))
    vf = [c for c in vf if c not in BLIND_SPOT_COLS]
    if len(vf) != NUM_POINTS:
        raise ValueError(f"Expected {NUM_POINTS} VF columns, got {len(vf)}: {vf[:3]}...")
    return vf


def load_and_clean_csv(fp: str, img_dir: Optional[str] = None,
                       minus_one_policy: str = MINUS_ONE_POLICY):
    """Returns (rows, IMAGE_COL, vf_cols). rows = list of dicts, as the notebooks expect."""
    df = pd.read_csv(fp)
    vf_cols = vf_columns(df.columns)

    # blind spots must really be constant -1, otherwise the column mapping is wrong
    for c in BLIND_SPOT_COLS:
        if c in df.columns and not (df[c] == -1).all():
            raise ValueError(f"{c} is not always -1 — the VF column order is not what we think.")

    n0 = len(df)
    ok = df[IMAGE_COL].astype(str).str.strip().str.lower().str.endswith((".jpg", ".jpeg", ".png"))
    df = df[ok].reset_index(drop=True)
    print(f"[DATA] {n0} rows in CSV, {n0 - len(df)} have no image -> {len(df)} rows used")

    if img_dir is not None:
        missing = [f for f in df[IMAGE_COL] if not os.path.exists(os.path.join(img_dir, f))]
        if missing:
            raise FileNotFoundError(f"{len(missing)} image files missing in {img_dir}, e.g. {missing[:3]}")
        print(f"[DATA] all {len(df)} image files found in {img_dir}")

    n_neg = int((df[vf_cols] == -1).values.sum())
    if minus_one_policy == "zero":
        df[vf_cols] = df[vf_cols].replace(-1, 0)
        print(f"[DATA] {n_neg} non-blind-spot '-1' (not seen) values recoded to 0 dB")
    elif minus_one_policy == "mask":
        print(f"[DATA] {n_neg} non-blind-spot '-1' values will be MASKED (sensitivity analysis)")
    else:
        raise ValueError("minus_one_policy must be 'zero' or 'mask'")

    df[vf_cols] = df[vf_cols].astype(float)
    print(f"[DATA] targets: {len(vf_cols)} columns {vf_cols[0]}..{vf_cols[-1]} "
          f"(dropped {BLIND_SPOT_COLS}); patients={df[SUBJECT_COL].nunique()}, "
          f"eyes={df.groupby(list(EYE_COLS)).ngroups}")
    return df.to_dict("records"), IMAGE_COL, vf_cols


# ============================================================== splitting
def patient_split(rows, train_frac=0.70, val_frac=0.15, seed=SPLIT_SEED, verbose=True):
    """#3/#4. Own random.Random(seed): same split no matter what ran before."""
    rng = random.Random(seed)
    ids = sorted({r[SUBJECT_COL] for r in rows})
    rng.shuffle(ids)
    n = len(ids)
    n_tr, n_va = int(train_frac * n), int(val_frac * n)
    tr_ids, va_ids, te_ids = set(ids[:n_tr]), set(ids[n_tr:n_tr + n_va]), set(ids[n_tr + n_va:])
    assert not (tr_ids & va_ids) and not (tr_ids & te_ids) and not (va_ids & te_ids)

    tr = [r for r in rows if r[SUBJECT_COL] in tr_ids]
    va = [r for r in rows if r[SUBJECT_COL] in va_ids]
    te = [r for r in rows if r[SUBJECT_COL] in te_ids]
    if verbose:
        print(f"[SPLIT seed={seed}] patients train/val/test = {len(tr_ids)}/{len(va_ids)}/{len(te_ids)}; "
              f"rows = {len(tr)}/{len(va)}/{len(te)}; patient overlap = 0 (asserted)")
        print(f"[SPLIT] test fingerprint (first 5 patient ids): {sorted(te_ids)[:5]}  "
              f"<- must be identical in every section/notebook")
    return tr, va, te


def patient_cv_folds(rows, n_folds=5, seed=SPLIT_SEED):
    """Patient-grouped K-fold. Yields (k, train_rows, test_rows).
    Inside each fold, carve a validation set out of train_rows with patient_split."""
    rng = random.Random(seed)
    ids = sorted({r[SUBJECT_COL] for r in rows})
    rng.shuffle(ids)
    chunks = [ids[i::n_folds] for i in range(n_folds)]
    for k in range(n_folds):
        hold = set(chunks[k])
        yield k, [r for r in rows if r[SUBJECT_COL] not in hold], [r for r in rows if r[SUBJECT_COL] in hold]


# ============================================================== OD/OC annotations
def _json_path(img_name: str, json_dir: str) -> str:
    base = os.path.splitext(os.path.basename(img_name))[0]
    p = os.path.join(json_dir, base + ".json")
    return p if os.path.exists(p) else ""


def read_labelme_polys(json_path: str):
    with open(json_path) as f:
        data = json.load(f)
    od, oc = [], []
    for sh in data.get("shapes", []):
        lab = str(sh.get("label", "")).strip().lower()
        pts = sh.get("points", [])
        if len(pts) < 3:
            continue
        if lab in {"od", "disc", "optic disc", "optic_disc"}:
            od.append(pts)
        elif lab in {"oc", "cup", "optic cup", "optic_cup"}:
            oc.append(pts)
    h = lambda p: max(y for _, y in p) - min(y for _, y in p)
    od = [max(od, key=h)] if od else []
    oc = [max(oc, key=h)] if oc else []
    return od, oc, (data.get("imageWidth"), data.get("imageHeight"))


def check_annotations(rows, json_dir: str, img_dir: str):
    """Stops the run if any image lacks an OD+OC annotation or the JSON size
    does not match the image (the old code silently used blank masks)."""
    bad = []
    for r in rows:
        name = r[IMAGE_COL]
        jp = _json_path(name, json_dir)
        if not jp:
            bad.append((name, "no json")); continue
        od, oc, (w, h) = read_labelme_polys(jp)
        if not od or not oc:
            bad.append((name, "missing OD or OC polygon")); continue
        if w is not None:
            with Image.open(os.path.join(img_dir, name)) as im:
                if im.size != (w, h):
                    bad.append((name, f"json size {(w, h)} != image {im.size}"))
    if bad:
        raise RuntimeError(f"{len(bad)} annotation problems, e.g. {bad[:5]}")
    print(f"[ANNOT] all {len(rows)} images have OD+OC polygons matching the image size")


def compute_cdr(img_name: str, json_dir: str) -> float:
    od, oc, _ = read_labelme_polys(_json_path(img_name, json_dir))
    h = lambda p: max(y for _, y in p) - min(y for _, y in p)
    return float(h(oc[0]) / h(od[0]))


def add_cdr(rows, json_dir: str):
    """Vertical cup-to-disc ratio from the expert outline. check_annotations()
    must have passed, so no value is ever imputed."""
    out = []
    for r in rows:
        r2 = dict(r)
        r2["CDR"] = compute_cdr(r2[IMAGE_COL], json_dir)
        out.append(r2)
    print(f"[CDR] computed for {len(out)}/{len(rows)} rows (0 imputed)")
    return out


def draw_masks(img_name, json_dir, size_wh):
    od_m, oc_m = Image.new("L", size_wh, 0), Image.new("L", size_wh, 0)
    od, oc, _ = read_labelme_polys(_json_path(img_name, json_dir))
    for p in od:
        ImageDraw.Draw(od_m).polygon([tuple(q) for q in p], fill=255)
    for p in oc:
        ImageDraw.Draw(oc_m).polygon([tuple(q) for q in p], fill=255)
    return od_m, oc_m


# ============================================================== clinical features
def fit_clinical_stats(train_rows, num_cols):
    bad = set(num_cols) & FORBIDDEN_INPUTS
    if bad:
        raise ValueError(f"{bad} are future-derived labels and cannot be inputs")
    stats = {}
    for c in num_cols:
        v = np.array([float(r[c]) for r in train_rows], dtype=float)
        if np.isnan(v).any():
            raise ValueError(f"clinical column {c} has missing values — decide how to handle them explicitly")
        sd = v.std() or 1.0
        stats[c] = (float(v.mean()), float(sd))
    return stats


def clinical_vector(r, stats, num_cols, use_gender=True):
    vec = [(float(r[c]) - stats[c][0]) / stats[c][1] for c in num_cols]
    if use_gender:
        g = str(r.get("GENDER", "")).strip().upper()
        if g not in ("M", "F"):
            raise ValueError(f"unexpected GENDER value {g!r}")
        vec.append(1.0 if g == "M" else 0.0)
    return torch.tensor(vec, dtype=torch.float32)


# ============================================================== dataset
class VFDataset(Dataset):
    """One dataset for every section.

    mode="rgb"       -> returns (x3, y, mask)                     sections 1, 2
    mode="rgb_mask"  -> returns (x5, y, mask)                     section 3
    clin_cols given  -> returns (x, x_clin, y, mask)              sections 4, 5, Swin
    """

    def __init__(self, rows, vf_cols, img_dir, train, mode="rgb", json_dir=None,
                 clin_cols=None, clin_stats=None, img_size=224, mirror_os=True,
                 rot_deg=10.0, scale=(0.95, 1.05)):
        assert mode in ("rgb", "rgb_mask")
        if mode == "rgb_mask":
            assert json_dir, "json_dir is required for mode='rgb_mask'"
        self.rows, self.vf_cols, self.img_dir = rows, vf_cols, img_dir
        self.train, self.mode, self.json_dir = train, mode, json_dir
        self.clin_cols, self.clin_stats = clin_cols, clin_stats
        self.size, self.mirror_os = img_size, mirror_os
        self.rot_deg, self.scale = rot_deg, scale

    def __len__(self):
        return len(self.rows)

    def _geom(self, imgs, resample_list):
        """Same random rotation/scale for the photo and its masks."""
        import torchvision.transforms.functional as TF
        if not self.train:
            return imgs
        ang = random.uniform(-self.rot_deg, self.rot_deg)
        sc = random.uniform(*self.scale)
        return [TF.affine(im, angle=ang, translate=[0, 0], scale=sc, shear=[0.0], interpolation=rs)
                for im, rs in zip(imgs, resample_list)]

    def __getitem__(self, i):
        import torchvision.transforms.functional as TF
        from torchvision.transforms import InterpolationMode as IM

        r = self.rows[i]
        name = r[IMAGE_COL]
        img = Image.open(os.path.join(self.img_dir, name)).convert("RGB")
        imgs, rs = [img], [IM.BILINEAR]
        if self.mode == "rgb_mask":
            od, oc = draw_masks(name, self.json_dir, img.size)
            imgs += [od, oc]; rs += [IM.NEAREST, IM.NEAREST]

        # #8: put every eye in right-eye orientation (VF values are already stored that way)
        if self.mirror_os and str(r["Laterality"]).upper() == "OS":
            imgs = [TF.hflip(im) for im in imgs]

        imgs = [TF.resize(im, [self.size, self.size], interpolation=m) for im, m in zip(imgs, rs)]
        imgs = self._geom(imgs, rs)

        x = TF.normalize(TF.to_tensor(imgs[0]), IMAGENET_MEAN, IMAGENET_STD)
        if self.mode == "rgb_mask":
            m = [(TF.to_tensor(im) > 0.5).float() for im in imgs[1:]]
            x = torch.cat([x] + m, dim=0)

        vals = [float(r[c]) for c in self.vf_cols]
        y = torch.tensor(vals, dtype=torch.float32)
        mask = torch.tensor([0.0 if v == -1 else 1.0 for v in vals], dtype=torch.float32)

        if self.clin_cols is not None:
            xc = clinical_vector(r, self.clin_stats, self.clin_cols)
            return x, xc, y, mask
        return x, y, mask


def make_loaders(train_rows, val_rows, test_rows, batch_size=16, num_workers=2, seed=42, **ds_kwargs):
    g = torch.Generator(); g.manual_seed(seed)
    mk = lambda rows, tr: DataLoader(
        VFDataset(rows, train=tr, **ds_kwargs), batch_size=batch_size, shuffle=tr,
        num_workers=num_workers, pin_memory=True, worker_init_fn=_seed_worker, generator=g)
    return mk(train_rows, True), mk(val_rows, False), mk(test_rows, False)


# ============================================================== models
_BACKBONES = {
    "resnet50":     ("resnet50", "ResNet50_Weights", "IMAGENET1K_V2"),
    "densenet201":  ("densenet201", "DenseNet201_Weights", "IMAGENET1K_V1"),
    "efficientnetb3": ("efficientnet_b3", "EfficientNet_B3_Weights", "IMAGENET1K_V1"),
    "mobilenetv3l": ("mobilenet_v3_large", "MobileNet_V3_Large_Weights", "IMAGENET1K_V2"),
}


def _widen_conv(conv: nn.Conv2d, in_ch: int) -> nn.Conv2d:
    new = nn.Conv2d(in_ch, conv.out_channels, conv.kernel_size, conv.stride,
                    conv.padding, bias=conv.bias is not None)
    with torch.no_grad():
        new.weight[:, :3] = conv.weight
        new.weight[:, 3:] = conv.weight.mean(1, keepdim=True).repeat(1, in_ch - 3, 1, 1)
        if conv.bias is not None:
            new.bias.copy_(conv.bias)
    return new


def build_backbone(name: str, in_ch: int = 3, pretrained: bool = True):
    """Returns (feature_extractor, feature_dim). Handles all four notebook backbones."""
    from torchvision import models
    fn, wcls, wname = _BACKBONES[name]
    weights = getattr(getattr(models, wcls), wname) if pretrained else None
    m = getattr(models, fn)(weights=weights)
    if name == "resnet50":
        dim = m.fc.in_features; m.fc = nn.Identity()
        if in_ch != 3: m.conv1 = _widen_conv(m.conv1, in_ch)
    elif name == "densenet201":
        dim = m.classifier.in_features; m.classifier = nn.Identity()
        if in_ch != 3: m.features.conv0 = _widen_conv(m.features.conv0, in_ch)
    elif name == "efficientnetb3":
        dim = m.classifier[1].in_features; m.classifier = nn.Identity()
        if in_ch != 3: m.features[0][0] = _widen_conv(m.features[0][0], in_ch)
    elif name == "mobilenetv3l":
        dim = m.classifier[0].in_features; m.classifier = nn.Identity()
        if in_ch != 3: m.features[0][0] = _widen_conv(m.features[0][0], in_ch)
    return m, dim


class VFNet(nn.Module):
    """CNN backbone (+ optional clinical MLP) -> 59 values.
    in_ch=3 for sections 1/2/4, in_ch=5 for sections 3/5. clin_dim=0 means image only."""

    def __init__(self, backbone="resnet50", in_ch=3, clin_dim=0, out_dim=NUM_POINTS, pretrained=True):
        super().__init__()
        self.backbone, dim = build_backbone(backbone, in_ch, pretrained)
        self.img_head = nn.Sequential(nn.Linear(dim, 512), nn.ReLU(inplace=True), nn.Dropout(0.25))
        self.clin_dim = clin_dim
        if clin_dim:
            self.clin_head = nn.Sequential(nn.Linear(clin_dim, 64), nn.ReLU(inplace=True),
                                           nn.Dropout(0.10), nn.Linear(64, 64), nn.ReLU(inplace=True))
        self.out = nn.Sequential(nn.Linear(512 + (64 if clin_dim else 0), 256),
                                 nn.ReLU(inplace=True), nn.Dropout(0.25), nn.Linear(256, out_dim))

    def forward(self, x, xclin=None):
        z = self.img_head(self.backbone(x))
        if self.clin_dim:
            z = torch.cat([z, self.clin_head(xclin)], 1)
        return self.out(z)


class SwinFusion(nn.Module):
    """Swin-T on RGB + small CNN on the 2 masks + clinical MLP.
    (This is what the code actually does — describe it this way in the paper.)"""

    def __init__(self, clin_dim, out_dim=NUM_POINTS, pretrained=True, dropout=0.25):
        super().__init__()
        from torchvision import models
        self.backbone = models.swin_t(weights=models.Swin_T_Weights.IMAGENET1K_V1 if pretrained else None)
        dim = self.backbone.head.in_features
        self.backbone.head = nn.Identity()
        self.mask_enc = nn.Sequential(
            nn.Conv2d(2, 32, 3, 2, 1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.clin_head = nn.Sequential(nn.Linear(clin_dim, 128), nn.ReLU(inplace=True),
                                       nn.Dropout(dropout), nn.Linear(128, 64), nn.ReLU(inplace=True))
        self.out = nn.Sequential(nn.Linear(dim + 128 + 64, 512), nn.ReLU(inplace=True),
                                 nn.Dropout(dropout), nn.Linear(512, out_dim))

    def forward(self, x5, xclin):
        z = torch.cat([self.backbone(x5[:, :3]), self.mask_enc(x5[:, 3:]), self.clin_head(xclin)], 1)
        return self.out(z)


def init_output_bias(model, train_rows, vf_cols):
    """Start every model from the mean field so early epochs are not spent
    learning 'most points are ~25 dB'."""
    Y = np.array([[float(r[c]) for c in vf_cols] for r in train_rows])
    M = Y != -1
    mean = (Y * M).sum(0) / np.clip(M.sum(0), 1, None)
    with torch.no_grad():
        model.out[-1].bias.copy_(torch.tensor(mean, dtype=torch.float32))


def make_optimizer(model, backbone_lr=1e-5, head_lr=1e-3, wd=1e-4):
    """#14: pretrained backbone learns slowly, new layers learn fast."""
    bb = [p for n, p in model.named_parameters() if n.startswith("backbone.")]
    hd = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    # the widened first conv has two brand-new channels; it stays in the backbone group
    return torch.optim.AdamW([{"params": bb, "lr": backbone_lr},
                              {"params": hd, "lr": head_lr}], weight_decay=wd)


# ============================================================== loss & training
def masked_loss(pred, true, mask, kind="huber", delta=HUBER_DELTA):
    m = mask.bool()
    if m.sum() == 0:
        return pred.sum() * 0.0
    p, t = pred[m], true[m]
    if kind == "huber":
        return F.huber_loss(p, t, delta=delta)
    if kind == "l1":
        return F.l1_loss(p, t)
    return F.mse_loss(p, t)


def _unpack(batch, device):
    batch = [b.to(device, non_blocking=True) for b in batch]
    if len(batch) == 4:
        x, xc, y, m = batch
    else:
        (x, y, m), xc = batch, None
    return x, xc, y, m


def run_epoch(model, loader, device, opt=None, loss_kind="huber"):
    train = opt is not None
    model.train(train)
    tot_loss = tot_abs = tot_pts = 0.0
    with torch.set_grad_enabled(train):
        for batch in loader:
            x, xc, y, m = _unpack(batch, device)
            pred = model(x, xc) if xc is not None else model(x)
            loss = masked_loss(pred, y, m, kind=loss_kind)
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            n_pts = m.sum().item()
            tot_loss += loss.item() * n_pts
            tot_abs += (torch.abs(pred - y) * m).sum().item()
            tot_pts += n_pts
    return {"loss": tot_loss / max(tot_pts, 1), "pointwise_mae": tot_abs / max(tot_pts, 1)}


def fit(model, train_dl, val_dl, ckpt_path, device, epochs=80, patience=12,
        min_delta=0.01, backbone_lr=1e-5, head_lr=1e-3, wd=1e-4, loss_kind="huber"):
    """Early stopping + checkpoint on VALIDATION pointwise MAE only. Never sees test."""
    os.makedirs(os.path.dirname(ckpt_path) or ".", exist_ok=True)
    opt = make_optimizer(model, backbone_lr, head_lr, wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", patience=4, factor=0.5)
    best, bad = float("inf"), 0
    for ep in range(1, epochs + 1):
        tr = run_epoch(model, train_dl, device, opt, loss_kind)
        va = run_epoch(model, val_dl, device, None, loss_kind)
        sched.step(va["pointwise_mae"])
        flag = ""
        if va["pointwise_mae"] < best - min_delta:
            best, bad = va["pointwise_mae"], 0
            torch.save({"model": model.state_dict(), "epoch": ep, "val_pmae": best}, ckpt_path)
            flag = "  * saved"
        else:
            bad += 1
        print(f"ep {ep:02d} | train pMAE {tr['pointwise_mae']:.3f} | val pMAE {va['pointwise_mae']:.3f}{flag}")
        if bad > patience:
            print(f"early stop at epoch {ep}; best val pMAE {best:.3f}")
            break
    model.load_state_dict(torch.load(ckpt_path, map_location=device)["model"])
    return model


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    Y, P, M = [], [], []
    for batch in loader:
        x, xc, y, m = _unpack(batch, device)
        p = model(x, xc) if xc is not None else model(x)
        Y.append(y.cpu()); P.append(p.cpu()); M.append(m.cpu())
    return torch.cat(Y).numpy(), torch.cat(P).numpy(), torch.cat(M).numpy().astype(bool)


# ============================================================== baselines
def _Y(rows, vf_cols):
    Y = np.array([[float(r[c]) for c in vf_cols] for r in rows])
    return Y, Y != -1


def baseline_mean_map(train_rows, eval_rows, vf_cols):
    """Predicts the training-set average field for everyone. No image, no clinical data."""
    tY, tM = _Y(train_rows, vf_cols)
    mean = (tY * tM).sum(0) / np.clip(tM.sum(0), 1, None)
    return np.tile(mean, (len(eval_rows), 1))


def baseline_clinical_only(train_rows, eval_rows, vf_cols, num_cols=("AGE",), use_gender=True):
    """Ridge regression on clinical features only. The CNN must beat THIS."""
    from sklearn.linear_model import RidgeCV
    stats = fit_clinical_stats(train_rows, list(num_cols))
    X = lambda rows: np.stack([clinical_vector(r, stats, list(num_cols), use_gender).numpy() for r in rows])
    tY, tM = _Y(train_rows, vf_cols)
    mean = (tY * tM).sum(0) / np.clip(tM.sum(0), 1, None)
    tY = np.where(tM, tY, mean)
    model = RidgeCV(alphas=np.logspace(-3, 3, 25)).fit(X(train_rows), tY)
    return model.predict(X(eval_rows))


# ============================================================== metrics
def _groups(rows):
    return np.array([r[SUBJECT_COL] for r in rows])


def report(y, p, m, rows, label="", n_boot=2000, seed=0, verbose=True):
    """Pointwise + mean-sensitivity metrics, 95% CI resampled over PATIENTS."""
    def core(y, p, m):
        e = (p - y)[m]
        yt = y[m]
        ms_t = np.array([y[i][m[i]].mean() for i in range(len(y))])
        ms_p = np.array([p[i][m[i]].mean() for i in range(len(y))])
        return {
            "pw_mae": np.abs(e).mean(),
            "pw_rmse": np.sqrt((e ** 2).mean()),
            "pw_r2": 1 - (e ** 2).sum() / ((yt - yt.mean()) ** 2).sum(),
            "within3dB": (np.abs(e) <= 3).mean() * 100,
            "ms_mae": np.abs(ms_p - ms_t).mean(),
            "ms_rmse": np.sqrt(((ms_p - ms_t) ** 2).mean()),
            "ms_r2": 1 - ((ms_p - ms_t) ** 2).sum() / ((ms_t - ms_t.mean()) ** 2).sum(),
        }

    res = core(y, p, m)
    g = _groups(rows)
    assert len(g) == len(y), "rows and predictions are not aligned (use shuffle=False loaders)"
    ug = np.unique(g)
    idx = {u: np.where(g == u)[0] for u in ug}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        s = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
        boots.append(core(y[s], p[s], m[s])["pw_mae"])
    res["pw_mae_ci"] = tuple(np.percentile(boots, [2.5, 97.5]))
    res = {k: (float(v) if not isinstance(v, tuple) else tuple(map(float, v))) for k, v in res.items()}
    if verbose:
        lo, hi = res["pw_mae_ci"]
        print(f"{label:32s} pw MAE {res['pw_mae']:.3f} [{lo:.3f},{hi:.3f}]  RMSE {res['pw_rmse']:.3f}  "
              f"R2 {res['pw_r2']:.3f}  <=3dB {res['within3dB']:.1f}%  | MS MAE {res['ms_mae']:.3f}  "
              f"MS R2 {res['ms_r2']:.3f}")
    return res


def save_predictions(path, y, p, m, rows, vf_cols):
    """One CSV per model: ids + true + pred, so plots/ensembles can be rebuilt without retraining."""
    ids = pd.DataFrame({"image": [r[IMAGE_COL] for r in rows],
                        "subject": [r[SUBJECT_COL] for r in rows],
                        "eye": [r["Laterality"] for r in rows]})
    t = pd.DataFrame(np.where(m, y, np.nan), columns=[f"true_{c}" for c in vf_cols])
    q = pd.DataFrame(p, columns=[f"pred_{c}" for c in vf_cols])
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    pd.concat([ids, t, q], axis=1).to_csv(path, index=False)
    print(f"[SAVED] {path}")
