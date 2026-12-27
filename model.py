"""LSTM kick classifier matching the TKD-Kick3 checkpoint format.

Preprocessing (normalize/resample/feature-build) is copied verbatim from
TKD-Kick3's train_kick3_baselines.py so inference matches training exactly.
Source: TKD-Kick3 (Zenodo 10.5281/zenodo.20390892, CC BY 4.0).
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn

HEAD = 0
LS, RS = 1, 2
LE, RE = 3, 4
LW, RW = 5, 6
LH, RH = 7, 8
LK, RK = 9, 10
LA, RA = 11, 12

KEYPOINT_NAMES = [
    "nose", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
    "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee",
    "l_ankle", "r_ankle",
]

# MediaPipe Pose landmark indices matching KEYPOINT_NAMES order.
MEDIAPIPE_LANDMARK_IDS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


class LSTMClassifier(nn.Module):
    def __init__(self, in_dim: int = 52, hidden: int = 128, num_layers: int = 2,
                 dropout: float = 0.2, num_classes: int = 3, bidir: bool = True) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=in_dim,
            hidden_size=hidden,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=bidir,
        )
        out_dim = hidden * (2 if bidir else 1)
        self.fc = nn.Linear(out_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        pooled = out.mean(dim=1)
        return self.fc(pooled)


def forward_fill_missing(kpts: np.ndarray, vis: np.ndarray, tau: float = 0.5) -> np.ndarray:
    T, J, _ = kpts.shape
    out = kpts.copy()
    for j in range(J):
        last = out[0, j].copy()
        for t in range(T):
            if vis[t, j] >= tau and np.isfinite(out[t, j]).all():
                last = out[t, j].copy()
            else:
                out[t, j] = last
    return out


def normalize_kpts(kpts: np.ndarray, vis: np.ndarray, tau: float = 0.5) -> np.ndarray:
    kpts = forward_fill_missing(kpts, vis, tau=tau)
    T, J, _ = kpts.shape
    out = np.zeros_like(kpts, dtype=np.float32)
    for t in range(T):
        v = vis[t]
        p = kpts[t]
        hip_ok = (v[LH] >= tau) and (v[RH] >= tau)
        sh_ok = (v[LS] >= tau) and (v[RS] >= tau)
        if hip_ok:
            center = 0.5 * (p[LH] + p[RH])
        elif sh_ok:
            center = 0.5 * (p[LS] + p[RS])
        else:
            center = p.mean(axis=0)
        sh_w = float(np.linalg.norm(p[LS] - p[RS])) if sh_ok else 0.0
        hip_w = float(np.linalg.norm(p[LH] - p[RH])) if hip_ok else 0.0
        scale = max(sh_w, hip_w, 1.0)
        out[t] = (p - center[None, :]) / scale
    return out


def resample_1d(x: np.ndarray, T_out: int) -> np.ndarray:
    T_in = x.shape[0]
    if T_in == T_out:
        return x.astype(np.float32)
    t_in = np.linspace(0.0, 1.0, num=T_in, dtype=np.float32)
    t_out = np.linspace(0.0, 1.0, num=T_out, dtype=np.float32)
    if x.ndim == 1:
        return np.interp(t_out, t_in, x).astype(np.float32)
    C = x.shape[1]
    y = np.zeros((T_out, C), dtype=np.float32)
    for c in range(C):
        y[:, c] = np.interp(t_out, t_in, x[:, c]).astype(np.float32)
    return y


def resample_kpts(kpts: np.ndarray, vis: np.ndarray, T_out: int) -> Tuple[np.ndarray, np.ndarray]:
    T_in, J, _ = kpts.shape
    if T_in == T_out:
        return kpts.astype(np.float32), vis.astype(np.float32)
    k2 = kpts.reshape(T_in, J * 2)
    k2r = resample_1d(k2, T_out).reshape(T_out, J, 2)
    vr = np.clip(resample_1d(vis, T_out), 0.0, 1.0)
    return k2r.astype(np.float32), vr.astype(np.float32)


def build_feat_52(kpts_a: np.ndarray) -> np.ndarray:
    T, J, _ = kpts_a.shape
    pos = kpts_a.reshape(T, J * 2).astype(np.float32)
    vel = np.zeros_like(pos, dtype=np.float32)
    vel[1:] = pos[1:] - pos[:-1]
    return np.concatenate([pos, vel], axis=1).astype(np.float32)


def load_checkpoint(ckpt_path: Path, device: str = "cpu"):
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    classes = ckpt.get("classes", ["front", "roundhouse", "axe"])
    hparams = ckpt.get("hparams", {})
    state = ckpt.get("model", ckpt)
    model = LSTMClassifier(
        in_dim=int(hparams.get("in_dim", 52)),
        hidden=int(hparams.get("lstm_hidden", 128)),
        num_layers=int(hparams.get("lstm_layers", 2)),
        dropout=float(hparams.get("dropout", 0.2)),
        num_classes=len(classes),
        bidir=bool(hparams.get("lstm_bidir", True)),
    )
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    T_out = int(hparams.get("T", 96))
    return model, classes, T_out


def predict_window(model: nn.Module, kpts: np.ndarray, vis: np.ndarray, T_out: int,
                    device: str = "cpu") -> Tuple[int, np.ndarray]:
    """kpts: (T,13,2) pixel coords, vis: (T,13). Returns (pred_class_idx, softmax_probs)."""
    kpts_n = normalize_kpts(kpts, vis, tau=0.5)
    kpts_a, _ = resample_kpts(kpts_n, vis, T_out)
    feat = build_feat_52(kpts_a)
    x = torch.from_numpy(feat).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
    return int(np.argmax(probs)), probs
