"""
vf_models.py -- CNN / Swin-T models with optional earlier-visit ("longitudinal") input.
No graph or attention-head code. Sits next to vf_core.py and does not replace anything in it.

  build_history_features(rows, vf_cols, train_rows, global_cols)  adds PREV_i / HIST_i / GAP / NPREV / HASPREV to every row
  history_layout(clin_cols, stats)                                where those sit inside the clinical vector
  VFHistNet(cnn_name, layout, in_ch)                              CNN + earlier visits
  VFSwin(clin_dim, use_masks, hist)                               Swin-T, optionally + OD/OC masks, + clinical vector, + earlier visits

The earlier visits of the SAME eye reach the model through the clinical-vector input that vf_core's
loader / fit / predict already support, so vf_core.py is unchanged. A longitudinal model outputs
(mean of earlier visits, per point) + (learned correction) and starts exactly at that baseline.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


# ============================================================ history features
def _vnum(r):
    return int(float(r["Visit Number"]))


def build_history_features(rows, vf_cols, train_rows, global_cols=("AGE",),
                           eye_cols=("SUBJECT NUMBER", "Laterality")):
    """Adds, IN PLACE, to every row dict:
         PREV_i  : sensitivity of point i at the most recent EARLIER visit of the same eye
         HIST_i  : mean sensitivity of point i over ALL earlier visits of the same eye
         GAP     : visit-number difference to that most recent earlier visit
         NPREV   : number of earlier visits,   HASPREV : 1 if there is any earlier visit
       Rows with no earlier visit (each eye's first visit) get the training mean map in
       PREV/HIST, GAP = 0, NPREV = 0, HASPREV = 0, so every row stays usable.
       Only earlier visits of the same eye are used, and an eye never crosses the
       patient-level split, so nothing leaks from val/test into train.
       Returns the list of clinical column names, in the order the loader will emit them
       (GENDER is appended LAST by vf_core.clinical_vector)."""
    n = len(vf_cols)
    mean_map = np.zeros(n)
    for j, c in enumerate(vf_cols):
        v = np.array([float(r[c]) for r in train_rows])
        v = v[v != -1]
        mean_map[j] = v.mean() if len(v) else 0.0

    def vec(r):
        v = np.array([float(r[c]) for c in vf_cols])
        return np.where(v == -1, mean_map, v)

    by_eye = {}
    for r in rows:
        by_eye.setdefault(tuple(r[c] for c in eye_cols), []).append(r)
    for k in by_eye:
        by_eye[k].sort(key=_vnum)

    for r in rows:
        earlier = [q for q in by_eye[tuple(r[c] for c in eye_cols)] if _vnum(q) < _vnum(r)]
        if earlier:
            prev = vec(earlier[-1])
            hist = np.mean([vec(q) for q in earlier], axis=0)
            gap, nprev, has = _vnum(r) - _vnum(earlier[-1]), len(earlier), 1
        else:
            prev = hist = mean_map
            gap, nprev, has = 0, 0, 0
        r["GAP"], r["NPREV"], r["HASPREV"] = float(gap), float(nprev), float(has)
        for i in range(n):
            r[f"PREV_{i}"] = float(prev[i])
            r[f"HIST_{i}"] = float(hist[i])

    glob = list(global_cols) + ["GAP", "NPREV", "HASPREV"]
    return glob + [f"PREV_{i}" for i in range(n)] + [f"HIST_{i}" for i in range(n)]


def history_layout(clin_cols, stats, n_points=59):
    """Where things sit inside the clinical vector that the loader produces, plus the
    mean/sd needed to turn a z-scored HIST value back into dB.
    Vector = [global cols..., PREV_0..n-1, HIST_0..n-1, GENDER]."""
    g = len(clin_cols) - 2 * n_points
    assert g >= 1 and clin_cols[g] == "PREV_0" and clin_cols[g + n_points] == "HIST_0", \
        "clin_cols must be [global..., PREV_*, HIST_*]"
    return dict(
        prev=(g, g + n_points),
        hist=(g + n_points, g + 2 * n_points),
        glob=list(range(g)) + [len(clin_cols)],         # global cols + GENDER (last)
        mu=np.array([stats[f"HIST_{i}"][0] for i in range(n_points)]),
        sd=np.array([stats[f"HIST_{i}"][1] for i in range(n_points)]),
        clin_total=len(clin_cols) + 1,
    )


def _hist_setup(self, hist):
    """Called inside __init__ (after super().__init__). Returns the size of the global part."""
    self.use_hist = hist is not None
    if hist is None:
        return 0
    self._pa, self._pb = hist["prev"]
    self._ha, self._hb = hist["hist"]
    self.register_buffer("glob_idx", torch.tensor(hist["glob"], dtype=torch.long))
    self.register_buffer("base_mu", torch.tensor(hist["mu"], dtype=torch.float32))
    self.register_buffer("base_sd", torch.tensor(hist["sd"], dtype=torch.float32))
    return len(hist["glob"])


def _hist_split(self, clin):
    """-> (global features (B, g), per-point features (B, N, 2), baseline in dB (B, N))."""
    prev = clin[:, self._pa:self._pb]
    hz = clin[:, self._ha:self._hb]
    return clin[:, self.glob_idx], torch.stack([prev, hz], dim=2), hz * self.base_sd + self.base_mu


# ====================================================================== models


class VFHistNet(nn.Module):
    """Plain CNN (no graph) + history: same layout as vf_core.VFNet, but the clinical vector
    carries the previous visits and the output is  mean-of-earlier-visits + correction.
    Parameter names start with 'backbone.' so vf_core.make_optimizer gives the backbone its low LR."""
    def __init__(self, backbone, hist, in_ch=3, num_points=59, pretrained=True):
        super().__init__()
        self.backbone, dim = _make_backbone(backbone, in_ch, pretrained)
        _hist_setup(self, hist)
        self.img_head = nn.Sequential(nn.Linear(dim, 512), nn.ReLU(inplace=True), nn.Dropout(0.25))
        self.clin_head = nn.Sequential(nn.Linear(hist["clin_total"], 64), nn.ReLU(inplace=True),
                                       nn.Dropout(0.10), nn.Linear(64, 64), nn.ReLU(inplace=True))
        self.out = nn.Sequential(nn.Linear(512 + 64, 256), nn.ReLU(inplace=True),
                                 nn.Dropout(0.25), nn.Linear(256, num_points))
        nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)

    def init_point_bias(self, train_rows, vf_cols):
        pass                                        # baseline comes from the history

    def forward(self, x, clin=None):
        if clin is None:
            raise ValueError("history model needs the clinical vector")
        _, _, base = _hist_split(self, clin)
        z = torch.cat([self.img_head(self.backbone(x)), self.clin_head(clin)], dim=1)
        return self.out(z) + base


class VFSwin(nn.Module):
    """Swin-T (ImageNet) + optional OD/OC mask CNN + optional clinical MLP -> 59 values.

    Layer names match vf_core.SwinFusion exactly when use_masks=True and clin_dim>0, so that
    model is the same as the one in your Section 6. The switches give the other combinations:
        use_masks=False, clin_dim=0   Swin-T on the ROI photo alone
        use_masks=True,  clin_dim=0   + OD/OC masks
        use_masks=False, clin_dim>0   + clinical vector (age, CDR, gender)
        hist=layout                   + visit history (clinical vector carries it); the output is
                                      mean-of-earlier-visits + correction, starting at that baseline
    Parameter names start with 'backbone.' so vf_core.make_optimizer gives Swin its low LR."""
    def __init__(self, clin_dim=0, use_masks=False, hist=None, out_dim=59, pretrained=True, dropout=0.25):
        super().__init__()
        from torchvision import models
        self.backbone = models.swin_t(weights=models.Swin_T_Weights.IMAGENET1K_V1 if pretrained else None)
        dim = self.backbone.head.in_features
        self.backbone.head = nn.Identity()
        _hist_setup(self, hist)
        if self.use_hist:
            clin_dim = hist["clin_total"]
        self.use_masks = use_masks
        self.mask_enc = nn.Sequential(
            nn.Conv2d(2, 32, 3, 2, 1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten()) if use_masks else None
        self.clin_head = nn.Sequential(nn.Linear(clin_dim, 128), nn.ReLU(inplace=True),
                                       nn.Dropout(dropout), nn.Linear(128, 64),
                                       nn.ReLU(inplace=True)) if clin_dim > 0 else None
        self.out = nn.Sequential(
            nn.Linear(dim + (128 if use_masks else 0) + (64 if clin_dim > 0 else 0), 512),
            nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(512, out_dim))
        if self.use_hist:
            nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)

    def init_point_bias(self, train_rows, vf_cols):
        pass

    def forward(self, x, clin=None):
        zs = [self.backbone(x[:, :3])]
        if self.mask_enc is not None:
            zs.append(self.mask_enc(x[:, 3:]))
        if self.clin_head is not None:
            if clin is None:
                raise ValueError("this Swin model needs the clinical vector")
            zs.append(self.clin_head(clin))
        y = self.out(torch.cat(zs, dim=1))
        if self.use_hist:
            _, _, base = _hist_split(self, clin)
            y = y + base
        return y


# ====================================================================== backbones
def _make_backbone(name, in_ch, pretrained):
    """Torchvision backbone with the classifier removed. Returns (module, feature_dim)."""
    from torchvision import models
    name = name.lower()
    spec = {
        "resnet50":       (models.resnet50,       "ResNet50_Weights",       "fc"),
        "densenet121":    (models.densenet121,    "DenseNet121_Weights",    "classifier"),
        "densenet201":    (models.densenet201,    "DenseNet201_Weights",    "classifier"),
        "efficientnetb3": (models.efficientnet_b3, "EfficientNet_B3_Weights", "classifier"),
        "mobilenetv3l":   (models.mobilenet_v3_large, "MobileNet_V3_Large_Weights", "classifier"),
    }
    if name not in spec:
        raise ValueError(f"unknown backbone {name}; choose from {list(spec)}")
    ctor, wname, head = spec[name]
    w = getattr(models, wname).DEFAULT if pretrained else None
    net = ctor(weights=w)

    if head == "fc":
        dim = net.fc.in_features
        net.fc = nn.Identity()
    else:
        cls = net.classifier
        dim = cls.in_features if isinstance(cls, nn.Linear) else \
            [m for m in cls.modules() if isinstance(m, nn.Linear)][0].in_features
        net.classifier = nn.Identity()

    if in_ch != 3:
        _widen_first_conv(net, in_ch)
    return net, dim


def _widen_first_conv(net, in_ch):
    """Replace the first conv with an in_ch-channel one; RGB weights are kept, extra
    channels start at the mean RGB weight."""
    for n_, m in net.named_modules():
        if isinstance(m, nn.Conv2d) and m.in_channels == 3:
            new = nn.Conv2d(in_ch, m.out_channels, m.kernel_size, m.stride, m.padding,
                            bias=m.bias is not None)
            with torch.no_grad():
                new.weight[:, :3] = m.weight
                new.weight[:, 3:] = m.weight.mean(1, keepdim=True)
                if m.bias is not None:
                    new.bias.copy_(m.bias)
            parent = net
            *path, last = n_.split(".")
            for p in path:
                parent = getattr(parent, p)
            setattr(parent, last, new)
            return
    raise RuntimeError("no 3-channel conv found to widen")
