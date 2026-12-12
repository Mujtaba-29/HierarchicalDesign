"""Shared dataset, splitting, scaling, VQ-VAE, and metric utilities for Phase 2 & 3.

Ensures zero data leakage across Phase 2 (VQ-VAE), Phase 3A (Forward Diffusion),
and Phase 3B (Inverse Diffusion) by persisting a single stratified 80/10/10 split
(seed=42) to Google Drive (`split_indices.json`) and fitting all stress/latent
normalizers strictly on the training partition.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# Ensure repo root and phase1_mixed_dim are importable
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from HierarchicalDesign import (
    Decoder_Attn,
    Encoder_Attn,
    HierarchicalDesignDiffusion,
    HierarchicalDesignDiffusion_PredictStressStrain,
    VQVAEModel,
    VectorQuantize,
    count_parameters,
)

# ---------------------------------------------------------------------------
# Phase 1 -> Phase 2/3 Shared Constants (matching phase1_mixed_dim/ASSUMPTIONS.md)
# ---------------------------------------------------------------------------
IMAGE_RES: int = 512
NUM_STRAIN_POINTS: int = 32
MAX_COMPRESSIVE_STRAIN: float = 0.60
STRAIN_GRID: np.ndarray = np.linspace(0.0, MAX_COMPRESSIVE_STRAIN, NUM_STRAIN_POINTS)

# RGB prototypes in [0, 1] order: [Void, 0D_dots, 1D_tubes, 2D_sheets, 3D_flakes]
PHASE_NAMES: Tuple[str, str, str, str] = ("0D_dots", "1D_tubes", "2D_sheets", "3D_flakes")
RGB_PROTOTYPES_01 = np.array(
    [
        [0.0, 0.0, 0.0],  # 0: Void (Black)
        [1.0, 0.0, 0.0],  # 1: 0D_dots (Red)
        [0.0, 1.0, 0.0],  # 2: 1D_tubes (Green)
        [0.0, 0.0, 1.0],  # 3: 2D_sheets (Blue)
        [1.0, 1.0, 0.0],  # 4: 3D_flakes (Yellow)
    ],
    dtype=np.float32,
)

# High-capacity 16x16 VQ-VAE configuration (512x512x3 -> 64x16x16, 256 codes)
# 5 downsamples (len(chann_enc)-2 = 5) and 5 upsamples (len(chann_dec)-1 = 5)
# preserve thin 1D CNTs (3-5 px) and 2D graphene sheets (4-7 px) without codebook collapse.
VQVAE_DEFAULT_CONFIG: Dict[str, Any] = {
    "im_res": 512,
    "input_dim": 3,
    "output_dim": 3,
    "hidden_dim": 64,
    "num_codebook_vectors": 256,
    "embedding_dim": 64,
    "chann_enc": [64, 64, 64, 128, 128, 256, 256],
    "chann_dec": [256, 256, 128, 128, 64, 64],
    "start_resolution_encoder": 512,
    "start_resolution_decoder": 16,
    "attn_resolutions": [16],
    "num_res_blocks_encoder": 2,
    "num_res_blocks_decoder": 2,
    "decay": 0.9,
    "commitment_weight": 0.25,
    "kmeans_init": True,
    "use_cosine_sim": True,
    "orthogonal_reg_weight": 0.0,
    "threshold_ema_dead_code": 2,
}

_TRAPEZOID = getattr(np, "trapezoid", getattr(np, "trapz", None))


def seed_everything(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer_cuda: bool = True) -> torch.device:
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def get_amp_config(device: torch.device, use_amp: bool = True) -> Tuple[bool, torch.dtype, bool]:
    """Return (amp_enabled, amp_dtype, use_grad_scaler) tailored to L4/A100 vs T4/CPU."""
    if not use_amp or device.type != "cuda":
        return False, torch.float32, False
    if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        # bf16 on L4 / A100 does not require GradScaler and avoids fp16 underflow
        return True, torch.bfloat16, False
    return True, torch.float16, True


def atomic_torch_save(obj: Any, path: Path) -> None:
    """Crash-safe atomic PyTorch checkpoint save (safe over Google Drive FUSE)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def atomic_json_save(obj: Any, path: Path) -> None:
    """Crash-safe atomic JSON save."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


class ModelEMA:
    """Exponential Moving Average wrapper safe for HierarchicalDesign.Diffusion.

    Solves two PyTorch 2.x / Imagen issues:
      1. Takes a freshly built shadow `ema_model` instead of `copy.deepcopy` (which fails
         on TorchScript `ScriptFunction` inside `GaussianDiffusionContinuousTimes`).
      2. Caches parameter and buffer lists at `__init__` (before `ElucidatedImagen.get_unet()`
         swaps `self.unets` from `nn.ModuleList` to a plain Python `list`), guaranteeing
         all U-Net parameters are always updated by EMA.
    """

    def __init__(
        self,
        online_model: nn.Module,
        ema_model: nn.Module,
        beta: float = 0.995,
        update_after_step: int = 50,
    ) -> None:
        self.online_model = online_model
        self.ema_model = ema_model
        self.beta = float(beta)
        self.update_after_step = int(update_after_step)
        self.step = 0

        self.ema_model.load_state_dict(self.online_model.state_dict())
        self.ema_model.eval()

        # Cache direct tensor references while self.unets is guaranteed to be nn.ModuleList
        self.online_params = list(self.online_model.parameters())
        self.ema_params = list(self.ema_model.parameters())
        self.online_buffers = list(self.online_model.buffers())
        self.ema_buffers = list(self.ema_model.buffers())
        assert len(self.online_params) > 0 and len(self.online_params) == len(self.ema_params)

        for p in self.ema_params:
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self) -> None:
        self.step += 1
        if self.step <= self.update_after_step:
            for p_ema, p_on in zip(self.ema_params, self.online_params):
                p_ema.data.copy_(p_on.data)
            for b_ema, b_on in zip(self.ema_buffers, self.online_buffers):
                b_ema.data.copy_(b_on.data)
            return
        decay = min(self.beta, (1.0 + self.step) / (10.0 + self.step))
        for p_ema, p_on in zip(self.ema_params, self.online_params):
            p_ema.data.mul_(decay).add_(p_on.data, alpha=1.0 - decay)
        for b_ema, b_on in zip(self.ema_buffers, self.online_buffers):
            b_ema.data.copy_(b_on.data)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "beta": self.beta,
            "update_after_step": self.update_after_step,
            "ema_model_state_dict": self.ema_model.state_dict(),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.step = int(state.get("step", 0))
        self.beta = float(state.get("beta", self.beta))
        self.update_after_step = int(state.get("update_after_step", self.update_after_step))
        if "ema_model_state_dict" in state:
            self.ema_model.load_state_dict(state["ema_model_state_dict"])
        else:
            self.ema_model.load_state_dict(state)


def scale_image(img_01: torch.Tensor) -> torch.Tensor:
    """Map [0, 1] image tensor to [-1, 1] (matches VQ_VAE_Microstructure.ipynb)."""
    return img_01 * 2.0 - 1.0


def unscale_image(img_m11: torch.Tensor) -> torch.Tensor:
    """Map [-1, 1] image tensor back to clamped [0, 1]."""
    return ((img_m11 + 1.0) * 0.5).clamp(0.0, 1.0)


def parse_stress_column(series: pd.Series) -> np.ndarray:
    """Parse the `stresses` CSV column via ast.literal_eval into (N, 32) float32 array."""
    rows: List[List[float]] = []
    for idx, entry in enumerate(series):
        vals = ast.literal_eval(entry) if isinstance(entry, str) else list(entry)
        if len(vals) < NUM_STRAIN_POINTS:
            raise ValueError(f"Row {idx} has only {len(vals)} stress points (< {NUM_STRAIN_POINTS}).")
        rows.append([float(v) for v in vals[:NUM_STRAIN_POINTS]])
    return np.asarray(rows, dtype=np.float32)


# ---------------------------------------------------------------------------
# 1. Stratified 80% / 10% / 10% Train / Val / Test Split (Zero Leakage)
# ---------------------------------------------------------------------------
def create_or_load_splits(
    master_csv: Path,
    split_json_path: Path,
    seed: int = 42,
    train_frac: float = 0.80,
    val_frac: float = 0.10,
    test_frac: float = 0.10,
    stratify_col: str = "regime",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Create or reload a deterministic regime-stratified 80/10/10 split JSON."""
    if abs((train_frac + val_frac + test_frac) - 1.0) > 1e-6:
        raise ValueError("train_frac + val_frac + test_frac must sum to 1.0")

    master_csv = Path(master_csv)
    split_json_path = Path(split_json_path)
    df = pd.read_csv(master_csv).reset_index(drop=True)
    if "sample_id" not in df.columns:
        df["sample_id"] = np.arange(len(df), dtype=int)

    csv_ids = df["sample_id"].astype(int).tolist()
    csv_id_set = set(csv_ids)

    if split_json_path.exists():
        split_data = json.loads(split_json_path.read_text(encoding="utf-8"))
        tr_set = set(int(x) for x in split_data["train_ids"])
        va_set = set(int(x) for x in split_data["val_ids"])
        te_set = set(int(x) for x in split_data["test_ids"])
        if (
            len(tr_set & va_set) == 0
            and len(tr_set & te_set) == 0
            and len(va_set & te_set) == 0
            and (tr_set | va_set | te_set) == csv_id_set
        ):
            return df, split_data
        print("[WARN] Existing split_indices.json does not match master_csv sample_ids; regenerating.")

    indices = np.arange(len(df))
    strat_labels = df[stratify_col].astype(str).values if stratify_col in df.columns else None

    # Check if every stratum has enough samples and split sizes >= number of classes
    n_classes = int(pd.Series(strat_labels).nunique()) if strat_labels is not None else 0
    n_temp_est = int(math.floor(len(df) * (val_frac + test_frac)))
    can_stratify = (
        strat_labels is not None
        and pd.Series(strat_labels).value_counts().min() >= 3
        and n_temp_est >= n_classes
    )

    train_idx, temp_idx = train_test_split(
        indices,
        test_size=(val_frac + test_frac),
        random_state=seed,
        stratify=strat_labels if can_stratify else None,
    )
    temp_strat = strat_labels[temp_idx] if can_stratify else None
    val_rel_size = test_frac / (val_frac + test_frac)
    n_test_est = int(math.floor(len(temp_idx) * val_rel_size))
    can_strat_temp = (
        temp_strat is not None
        and pd.Series(temp_strat).value_counts().min() >= 2
        and n_test_est >= int(pd.Series(temp_strat).nunique())
    )

    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=val_rel_size,
        random_state=seed,
        stratify=temp_strat if can_strat_temp else None,
    )

    train_idx = np.sort(train_idx)
    val_idx = np.sort(val_idx)
    test_idx = np.sort(test_idx)

    train_ids = df.loc[train_idx, "sample_id"].astype(int).tolist()
    val_ids = df.loc[val_idx, "sample_id"].astype(int).tolist()
    test_ids = df.loc[test_idx, "sample_id"].astype(int).tolist()

    # Strict zero-leakage assertion
    assert len(set(train_ids) & set(val_ids)) == 0
    assert len(set(train_ids) & set(test_ids)) == 0
    assert len(set(val_ids) & set(test_ids)) == 0
    assert len(train_ids) + len(val_ids) + len(test_ids) == len(df)

    regime_summary: Dict[str, Dict[str, int]] = {}
    if stratify_col in df.columns:
        for split_name, idxs in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
            vc = df.loc[idxs, stratify_col].astype(str).value_counts().sort_index().to_dict()
            regime_summary[split_name] = {str(k): int(v) for k, v in vc.items()}

    split_data = {
        "seed": int(seed),
        "stratify_col": stratify_col,
        "master_csv": str(master_csv),
        "n_total": int(len(df)),
        "fractions": {"train": train_frac, "val": val_frac, "test": test_frac},
        "counts": {"train": len(train_ids), "val": len(val_ids), "test": len(test_ids)},
        "train_idx": [int(i) for i in train_idx.tolist()],
        "val_idx": [int(i) for i in val_idx.tolist()],
        "test_idx": [int(i) for i in test_idx.tolist()],
        "train_ids": train_ids,
        "val_ids": val_ids,
        "test_ids": test_ids,
        "regime_counts": regime_summary,
    }
    atomic_json_save(split_data, split_json_path)
    return df, split_data


# ---------------------------------------------------------------------------
# 2. Stress & Latent Scalers (Fitted Strictly on Train Split)
# ---------------------------------------------------------------------------
class StressScaler:
    """Invertible normalizer mapping 32-point stress curves to [-1, 1].

    Default `signed_log1p` mode handles multi-order-of-magnitude compressive stress
    variation across pure 0D (~10^3 MPa) to quaternary 0D-3D (~10^5 MPa) while
    preserving high resolution in the low-strain elastic regime (eps in [0, 0.10]).
    """

    def __init__(
        self,
        mode: str = "signed_log1p",
        log_scale: float = 100.0,
        u_min: float = 0.0,
        u_max: float = 1.0,
    ) -> None:
        if mode not in ("signed_log1p", "linear"):
            raise ValueError(f"Unsupported stress norm mode: {mode}")
        self.mode = mode
        self.log_scale = float(log_scale)
        self.u_min = float(u_min)
        self.u_max = float(u_max)

    def _forward_nonlinear(self, x: np.ndarray) -> np.ndarray:
        if self.mode == "linear":
            return x
        return np.sign(x) * np.log1p(np.abs(x) / self.log_scale)

    def _inverse_nonlinear(self, u: np.ndarray) -> np.ndarray:
        if self.mode == "linear":
            return u
        return np.sign(u) * self.log_scale * np.expm1(np.abs(u))

    def fit(self, train_stresses: np.ndarray) -> "StressScaler":
        u = self._forward_nonlinear(np.asarray(train_stresses, dtype=np.float64))
        self.u_min = float(np.min(u))
        self.u_max = float(np.max(u))
        if abs(self.u_max - self.u_min) < 1e-8:
            self.u_max = self.u_min + 1.0
        return self

    def transform(self, stresses: np.ndarray) -> np.ndarray:
        u = self._forward_nonlinear(np.asarray(stresses, dtype=np.float64))
        norm = 2.0 * (u - self.u_min) / (self.u_max - self.u_min) - 1.0
        return np.clip(norm, -1.0, 1.0).astype(np.float32)

    def inverse_transform(self, norm_stresses: np.ndarray) -> np.ndarray:
        norm = np.asarray(norm_stresses, dtype=np.float64)
        u = 0.5 * (norm + 1.0) * (self.u_max - self.u_min) + self.u_min
        return self._inverse_nonlinear(u).astype(np.float32)

    def inverse_transform_torch(self, norm_stresses: torch.Tensor) -> torch.Tensor:
        """Differentiable PyTorch inverse transform from [-1, 1] back to physical stress (MPa)."""
        u = 0.5 * (norm_stresses.float() + 1.0) * (float(self.u_max) - float(self.u_min)) + float(self.u_min)
        if self.mode == "linear":
            return u
        u_safe = u.clamp(-14.0, 14.0)
        return torch.sign(u_safe) * float(self.log_scale) * torch.expm1(torch.abs(u_safe))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "log_scale": self.log_scale,
            "u_min": self.u_min,
            "u_max": self.u_max,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "StressScaler":
        return cls(
            mode=str(d["mode"]),
            log_scale=float(d["log_scale"]),
            u_min=float(d["u_min"]),
            u_max=float(d["u_max"]),
        )


class LatentScaler:
    """Symmetric scalar normalizer mapping VQ-VAE latents cleanly inside [-1, 1]."""

    def __init__(self, scale: float = 1.0) -> None:
        self.scale = float(max(scale, 1e-6))

    def fit(self, train_latents: torch.Tensor | np.ndarray, quantile: float = 0.999) -> "LatentScaler":
        arr = (
            train_latents.detach().cpu().float().numpy()
            if isinstance(train_latents, torch.Tensor)
            else np.asarray(train_latents, dtype=np.float32)
        )
        q = float(np.quantile(np.abs(arr), quantile))
        self.scale = max(q, 1.0)
        return self

    def transform(self, z: torch.Tensor) -> torch.Tensor:
        return (z / self.scale).clamp(-1.0, 1.0)

    def inverse_transform(self, z_norm: torch.Tensor) -> torch.Tensor:
        return z_norm * self.scale

    def to_dict(self) -> Dict[str, Any]:
        return {"scale": self.scale}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "LatentScaler":
        return cls(scale=float(d["scale"]))


# ---------------------------------------------------------------------------
# 3. Mechanical & Image Quality Metrics (SSIM, Phase Conservation, E_c, U_T)
# ---------------------------------------------------------------------------
PHASE_FEATURE_DIM: int = 6  # [phi_0d, phi_1d, phi_2d, phi_3d, phi_total, phi_1d+phi_2d]


def decompose_rgb_to_soft_phases(rgb_01: np.ndarray) -> np.ndarray:
    """Decompose a [0, 1] RGB image (H, W, 3) into 4 channel-excess phase scores (H, W, 4).

    Matches the exact Phase 1 bijective RGB palette (Void=(0,0,0), 0D=Red(1,0,0),
    1D=Green(0,1,0), 2D=Blue(0,0,1), 3D=Yellow(1,1,0)) via channel-excess formulas so
    achromatic gray/white background bleed produces identically 0.0:
      - 0D (Red)    : max(R - max(G, B), 0)
      - 1D (Green)  : max(G - max(R, B), 0)
      - 2D (Blue)   : max(B - max(R, G), 0)
      - 3D (Yellow) : max(min(R, G) - B, 0)
    """
    rgb = np.clip(np.asarray(rgb_01, dtype=np.float32), 0.0, 1.0)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got {rgb.shape}")
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    s_0d = np.maximum(r - np.maximum(g, b), 0.0)
    s_1d = np.maximum(g - np.maximum(r, b), 0.0)
    s_2d = np.maximum(b - np.maximum(r, g), 0.0)
    s_3d = np.maximum(np.minimum(r, g) - b, 0.0)
    return np.stack([s_0d, s_1d, s_2d, s_3d], axis=-1)


def _periodic_binary_closing(mask: np.ndarray, pad: int = 4) -> np.ndarray:
    """Apply 3x3 8-connected binary closing with periodic wrap padding."""
    from scipy.ndimage import binary_closing

    if not np.any(mask):
        return mask
    m_pad = np.pad(mask, pad, mode="wrap")
    out = binary_closing(m_pad, structure=np.ones((3, 3), dtype=bool))
    return out[pad:-pad, pad:-pad]


def rgb_01_to_rve_4ch(
    rgb_01: np.ndarray,
    channel_thresholds: Tuple[float, float, float, float] = (0.30, 0.22, 0.20, 0.28),
    min_thresholds: Tuple[float, float, float, float] = (0.07, 0.05, 0.04, 0.06),
    presence_peak_min: Tuple[float, float, float, float] = (0.12, 0.09, 0.07, 0.09),
    preserve_percolation: bool = True,
    target_phi: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Convert a [0, 1] RGB image (H, W, 3) to a mutually exclusive (H, W, 4) uint8 RVE.

    - On crisp Phase 1 RGB PNGs, performs exact lossless inversion matching ASSUMPTIONS.md.
    - On soft VQ-VAE / inverse-diffusion decoded RGBs, uses channel-excess decomposition,
      peak-attenuation-compensated mass-conserving quantile thresholding, 1-px periodic
      filament healing for thin 1D CNTs (ch 1) & 2D graphene sheets (ch 2), and
      threshold-normalized confidence tie-breaking so softly decoded 2D and 3D phases
      are accurately recovered without being suppressed by Void or 0D halos.
    """
    scores = decompose_rgb_to_soft_phases(rgb_01)  # (H, W, 4)
    h, w, _ = scores.shape
    max_s = scores.max(axis=-1)
    is_soft = float(np.mean((max_s > 0.04) & (max_s < 0.96))) > 0.005

    if not is_soft:
        best_ch = np.argmax(scores, axis=-1)
        rve = np.zeros((h, w, 4), dtype=np.uint8)
        for ch in range(4):
            rve[(max_s >= 0.5) & (best_ch == ch), ch] = 255
        return rve

    cand_masks = np.zeros((h, w, 4), dtype=bool)
    eff_thresholds = np.ones(4, dtype=np.float32)
    peak_floors = (0.45, 0.55, 0.35, 0.45)

    for ch in range(4):
        sc = scores[:, :, ch]
        soft_mass = float(sc.mean())
        if soft_mass < 0.0010:
            continue
        p995 = float(np.quantile(sc, 0.995))
        if p995 < float(presence_peak_min[ch]):
            continue

        if target_phi is not None:
            desired_phi = float(np.clip(target_phi[ch], 0.0, 0.65))
        else:
            # Peak-attenuation compensation: under decoder smoothing + attenuation,
            # soft_mass ~= phi * eff_peak; dividing by clamped p995 recovers true volume fraction.
            eff_peak = max(min(p995, 1.0), peak_floors[ch])
            desired_phi = min(soft_mass / eff_peak, 0.60)

        t_base = float(channel_thresholds[ch])
        t_min = float(min_thresholds[ch])
        if desired_phi > 1e-4:
            q_thresh = float(np.quantile(sc, max(0.0, 1.0 - desired_phi)))
            t_eff = float(np.clip(q_thresh, t_min, 0.65))
        else:
            t_eff = t_base
        eff_thresholds[ch] = max(t_eff, 1e-4)

        m = sc >= t_eff
        if preserve_percolation and ch in (1, 2) and np.any(m):
            # Heal 1-px VQ-VAE breaks along thin 1D/2D filaments where soft support >= 65% t_eff
            closed = _periodic_binary_closing(m)
            m = m | (closed & (sc >= 0.65 * t_eff))
        cand_masks[:, :, ch] = m

    # Threshold-normalized confidence tie-breaking prevents faint 0D halos from stealing thin 2D/1D pixels
    rel_conf = scores / eff_thresholds[None, None, :]
    masked_conf = np.where(cand_masks, rel_conf + 1e-6, -1.0)
    best_ch = np.argmax(masked_conf, axis=-1)
    has_any = np.any(cand_masks, axis=-1)

    rve = np.zeros((h, w, 4), dtype=np.uint8)
    for ch in range(4):
        rve[has_any & (best_ch == ch), ch] = 255
    return rve


@torch.no_grad()
def verify_vqvae_decoding_calibration(
    vqvae: VQVAEModel,
    z_quant_all: torch.Tensor,
    df: pd.DataFrame,
    test_idx: Sequence[int],
    device: torch.device,
    n_samples: int = 10,
    use_amp: bool = True,
) -> pd.DataFrame:
    """Decode `n_samples` diverse held-out test RVEs from cached `z_quant` and verify phi_0d..phi_3d recovery."""
    vqvae.eval()
    amp_enabled, amp_dtype, _ = get_amp_config(device, use_amp=use_amp)

    # Prefer diverse regimes covering pure_2d, pure_3d, binary_0d_2d, quaternary_0d_1d_2d_3d, etc.
    preferred_regimes = [
        "pure_2d",
        "pure_3d",
        "binary_0d_2d",
        "binary_1d_2d",
        "binary_2d_3d",
        "ternary_0d_1d_2d",
        "ternary_0d_2d_3d",
        "quaternary_0d_1d_2d_3d",
        "pure_0d",
        "pure_1d",
    ]
    chosen: List[int] = []
    used: set[int] = set()
    if "regime" in df.columns:
        for reg in preferred_regimes:
            for idx in test_idx:
                if idx not in used and str(df.iloc[idx]["regime"]) == reg:
                    chosen.append(int(idx))
                    used.add(int(idx))
                    break
            if len(chosen) >= n_samples:
                break
    for idx in test_idx:
        if len(chosen) >= n_samples:
            break
        if int(idx) not in used:
            chosen.append(int(idx))
            used.add(int(idx))

    rows: List[Dict[str, Any]] = []
    for start in range(0, len(chosen), 2):
        batch_ids = chosen[start : start + 2]
        z_b = z_quant_all[batch_ids].to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            x_hat = vqvae.decode(z_b)
        imgs_01 = unscale_image(x_hat.float()).permute(0, 2, 3, 1).cpu().numpy()

        for k, idx in enumerate(batch_ids):
            rve_dec = rgb_01_to_rve_4ch(imgs_01[k])
            phi_dec = phase_fractions_from_rve(rve_dec)
            row = df.iloc[idx]
            gt = np.array([float(row["phi_0d"]), float(row["phi_1d"]), float(row["phi_2d"]), float(row["phi_3d"])])
            rows.append(
                {
                    "sample_id": int(row["sample_id"]),
                    "regime": str(row["regime"]) if "regime" in df.columns else "unknown",
                    "gt_0d": round(gt[0], 4),
                    "dec_0d": round(float(phi_dec[0]), 4),
                    "gt_1d": round(gt[1], 4),
                    "dec_1d": round(float(phi_dec[1]), 4),
                    "gt_2d": round(gt[2], 4),
                    "dec_2d": round(float(phi_dec[2]), 4),
                    "gt_3d": round(gt[3], 4),
                    "dec_3d": round(float(phi_dec[3]), 4),
                    "mae_2d": round(abs(gt[2] - float(phi_dec[2])), 4),
                    "mae_3d": round(abs(gt[3] - float(phi_dec[3])), 4),
                }
            )
    return pd.DataFrame(rows)


def build_forward_cond_tensor(
    z_norm: torch.Tensor,
    phi_4d: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Build joint conditioning tensor (B, C+6, L+2) for Phase 3A Forward Diffusion.

    Combines:
      1. Spatial VQ-VAE latents `z_norm` of shape (B, C, L) (e.g., (B, 64, 256))
      2. Explicit 6D physical phase channels `[phi_0d, phi_1d, phi_2d, phi_3d, phi_total, phi_1d+phi_2d]`
         mapped into [-1, 1] and broadcast across all L tokens -> (B, C+6, L)
      3. Two global channel-wise pooled latent summary tokens (`mean`, `std` across L)
         concatenated with the 6D phase channels -> (B, C+6, L+2) (e.g., (B, 70, 258)).
    """
    bsz, _, seq_len = z_norm.shape
    device = z_norm.device
    dtype = z_norm.dtype

    if phi_4d is None:
        phi_4d = torch.zeros((bsz, 4), device=device, dtype=dtype)
    else:
        phi_4d = phi_4d.to(device=device, dtype=dtype)

    phi_total = phi_4d.sum(dim=-1, keepdim=True)
    phi_backbone = phi_4d[:, 1:2] + phi_4d[:, 2:3]
    phi_6d = torch.cat([phi_4d, phi_total, phi_backbone], dim=-1)  # (B, 6)
    phi_norm = (phi_6d / 0.25 - 1.0).clamp(-1.0, 2.0)

    phi_spatial = phi_norm.unsqueeze(-1).expand(bsz, PHASE_FEATURE_DIM, seq_len)
    spatial_tokens = torch.cat([z_norm, phi_spatial], dim=1)  # (B, C+6, L)

    z_mean = z_norm.mean(dim=-1, keepdim=True)
    z_std = z_norm.std(dim=-1, keepdim=True, unbiased=False)
    phi_tok = phi_norm.unsqueeze(-1)
    tok_mean = torch.cat([z_mean, phi_tok], dim=1)
    tok_std = torch.cat([z_std, phi_tok], dim=1)

    return torch.cat([spatial_tokens, tok_mean, tok_std], dim=-1)  # (B, C+6, L+2)


def rve_4ch_to_rgb_uint8(rve_4ch: np.ndarray) -> np.ndarray:
    """Render a mutually exclusive (H, W, 4) uint8 RVE back to crisp (H, W, 3) uint8 RGB."""
    rgb = np.zeros((rve_4ch.shape[0], rve_4ch.shape[1], 3), dtype=np.uint8)
    for ch in range(4):
        color = (RGB_PROTOTYPES_01[ch + 1] * 255.0).astype(np.uint8)
        rgb[rve_4ch[:, :, ch] > 0] = color
    return rgb


def phase_fractions_from_rve(rve_4ch: np.ndarray) -> np.ndarray:
    """Return [phi_0d, phi_1d, phi_2d, phi_3d] from a (H, W, 4) uint8 RVE array."""
    n_px = float(rve_4ch.shape[0] * rve_4ch.shape[1])
    return np.array(
        [float(np.count_nonzero(rve_4ch[:, :, c])) / n_px for c in range(4)],
        dtype=np.float64,
    )


def _gaussian_window_2d(window_size: int, sigma: float, channels: int, device: torch.device) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g1d = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d)
    return g2d.view(1, 1, window_size, window_size).repeat(channels, 1, 1, 1)


@torch.no_grad()
def compute_ssim_batch(
    x_true_01: torch.Tensor,
    x_pred_01: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
) -> torch.Tensor:
    """Compute per-image SSIM for [0, 1] RGB batches of shape (B, C, H, W)."""
    c = x_true_01.shape[1]
    window = _gaussian_window_2d(window_size, sigma, c, x_true_01.device)
    pad = window_size // 2

    mu1 = F.conv2d(x_true_01, window, padding=pad, groups=c)
    mu2 = F.conv2d(x_pred_01, window, padding=pad, groups=c)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2

    sigma1_sq = F.conv2d(x_true_01 * x_true_01, window, padding=pad, groups=c) - mu1_sq
    sigma2_sq = F.conv2d(x_pred_01 * x_pred_01, window, padding=pad, groups=c) - mu2_sq
    sigma12 = F.conv2d(x_true_01 * x_pred_01, window, padding=pad, groups=c) - mu1_mu2

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return ssim_map.mean(dim=(1, 2, 3))


def compute_mechanical_metrics(
    strains: Sequence[float] | np.ndarray,
    stresses: Sequence[float] | np.ndarray,
    elastic_strain_max: float = 0.10,
) -> Dict[str, float]:
    """Compute baseline-corrected Young's modulus E_c (MPa) and toughness U_T (MJ/m^3)."""
    eps = np.asarray(strains, dtype=np.float64)
    sig_raw = np.asarray(stresses, dtype=np.float64)
    sig = sig_raw - sig_raw[0]

    mask = eps <= (elastic_strain_max + 1e-9)
    if np.count_nonzero(mask) < 3:
        mask[:4] = True
    e_fit = eps[mask]
    s_fit = sig[mask]
    denom = float(np.dot(e_fit, e_fit))
    youngs_modulus = float(np.dot(e_fit, s_fit) / denom) if denom > 0.0 else 0.0

    if youngs_modulus <= 0.0:
        pos_idx = np.where(sig > 1e-3)[0]
        if len(pos_idx) >= 2:
            i0 = max(0, int(pos_idx[0]) - 1)
            i1 = min(len(eps), i0 + 5)
            de = eps[i0:i1] - eps[i0]
            ds = sig[i0:i1] - sig[i0]
            d2 = float(np.dot(de, de))
            youngs_modulus = float(np.dot(de, ds) / d2) if d2 > 0.0 else 0.0
        youngs_modulus = max(0.0, youngs_modulus)

    toughness = float(_TRAPEZOID(np.maximum(sig, 0.0), eps))
    peak_stress = float(np.max(sig))
    return {
        "youngs_modulus": youngs_modulus,
        "toughness": toughness,
        "peak_stress": peak_stress,
    }


def safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute R^2 safely even on tiny local smoke-test subsets."""
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    if len(y_true) < 2 or np.std(y_true) < 1e-12:
        return float("nan")
    return float(r2_score(y_true, y_pred))


# ---------------------------------------------------------------------------
# 4. PyTorch Datasets & Model Builders
# ---------------------------------------------------------------------------
class MicrostructureImageDataset(Dataset):
    """Loads 512x512 RGB PNGs from dataset_master.csv matching VQ_VAE_Microstructure.ipynb."""

    def __init__(
        self,
        df: pd.DataFrame,
        dataset_root: Path,
        im_res: int = IMAGE_RES,
        augment: bool = False,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.paths = df["microstructure"].astype(str).tolist()
        self.sample_ids = df["sample_id"].astype(int).tolist()
        self.regimes = (
            df["regime"].astype(str).tolist()
            if "regime" in df.columns
            else ["unknown"] * len(df)
        )
        t_list: List[Any] = []
        if augment:
            t_list.extend(
                [
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomVerticalFlip(p=0.5),
                ]
            )
        t_list.extend(
            [
                transforms.Resize((im_res, im_res), interpolation=transforms.InterpolationMode.NEAREST),
                transforms.ToTensor(),
            ]
        )
        self.transform = transforms.Compose(t_list)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path = self.dataset_root / self.paths[idx]
        im_pil = Image.open(img_path).convert("RGB")
        img = scale_image(self.transform(im_pil))
        return img, self.sample_ids[idx]


class LatentStressDataset(Dataset):
    """Paired (VQ-VAE latent sequence (C, H*W), normalized stress curve (32,)) dataset."""

    def __init__(
        self,
        latents_norm: torch.Tensor,
        stresses_norm: torch.Tensor,
        sample_ids: Sequence[int],
    ) -> None:
        assert latents_norm.shape[0] == stresses_norm.shape[0] == len(sample_ids)
        self.latents_norm = latents_norm.float()
        self.stresses_norm = stresses_norm.float()
        self.sample_ids = [int(s) for s in sample_ids]

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        return self.latents_norm[idx], self.stresses_norm[idx], self.sample_ids[idx]


def is_state_dict_compatible(
    ckpt_state_dict: Dict[str, torch.Tensor],
    model_state_dict: Dict[str, torch.Tensor],
) -> Tuple[bool, str]:
    """Check whether a checkpoint state_dict has identical keys and tensor shapes."""
    ckpt_keys = set(ckpt_state_dict.keys())
    model_keys = set(model_state_dict.keys())
    if ckpt_keys != model_keys:
        missing = len(model_keys - ckpt_keys)
        extra = len(ckpt_keys - model_keys)
        return False, f"key mismatch (missing={missing}, unexpected={extra})"
    for k in model_keys:
        if tuple(ckpt_state_dict[k].shape) != tuple(model_state_dict[k].shape):
            return (
                False,
                f"shape mismatch on '{k}': ckpt={tuple(ckpt_state_dict[k].shape)} vs model={tuple(model_state_dict[k].shape)}",
            )
    return True, "ok"


def clear_stale_vqvae_artifacts(
    models_dir: Path,
    expected_model: nn.Module,
) -> List[str]:
    """Detect and clear stale VQ-VAE / latent cache / diffusion checkpoints if shapes mismatch.

    Returns a list of removed file names so Colab runs never crash when upgrading
    from an earlier hidden_dim=16 / 8x8 checkpoint to hidden_dim=64 / 16x16.
    """
    models_dir = Path(models_dir)
    model_sd = expected_model.state_dict()
    stale_detected = False
    reason = ""

    for name in ("vqvae_last.pt", "vqvae_best.pt"):
        p = models_dir / name
        if not p.exists():
            continue
        try:
            ckpt = torch.load(p, map_location="cpu", weights_only=False)
            sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            ok, msg = is_state_dict_compatible(sd, model_sd)
            if not ok:
                stale_detected = True
                reason = f"{name}: {msg}"
                break
        except Exception as exc:
            stale_detected = True
            reason = f"{name}: unreadable ({exc})"
            break

    removed: List[str] = []
    if stale_detected:
        print(f"[STALE CHECKPOINT GUARD] Incompatible VQ-VAE artifacts detected ({reason}). Clearing stale files...")
        for fname in (
            "vqvae_best.pt",
            "vqvae_last.pt",
            "vqvae_history.csv",
            "vqvae_latents.pt",
            "forward_diffusion_best.pt",
            "forward_diffusion_last.pt",
            "inverse_diffusion_best.pt",
            "inverse_diffusion_last.pt",
        ):
            fp = models_dir / fname
            if fp.exists():
                fp.unlink()
                removed.append(fname)
        print(f"[STALE CHECKPOINT GUARD] Removed: {removed}")
    return removed


def build_vqvae(
    device: torch.device,
    config: Optional[Dict[str, Any]] = None,
) -> Tuple[VQVAEModel, Dict[str, Any]]:
    """Build the high-capacity attention VQ-VAE model (default: 512x512x3 -> 64x16x16)."""
    cfg = dict(VQVAE_DEFAULT_CONFIG)
    if config:
        cfg.update(config)

    codebook = VectorQuantize(
        dim=cfg["hidden_dim"],
        codebook_dim=cfg["embedding_dim"],
        codebook_size=cfg["num_codebook_vectors"],
        decay=cfg["decay"],
        commitment_weight=cfg["commitment_weight"],
        kmeans_init=cfg["kmeans_init"],
        accept_image_fmap=True,
        use_cosine_sim=cfg["use_cosine_sim"],
        orthogonal_reg_weight=cfg["orthogonal_reg_weight"],
        threshold_ema_dead_code=cfg.get("threshold_ema_dead_code", 2),
    )
    encoder = Encoder_Attn(
        image_channels=cfg["input_dim"],
        latent_dim=cfg["hidden_dim"],
        channels=cfg["chann_enc"],
        start_resolution_VAE_encoder=cfg["start_resolution_encoder"],
        attn_resolutions_VAE_encoder=cfg["attn_resolutions"],
        num_res_blocks_encoder=cfg["num_res_blocks_encoder"],
    )
    decoder = Decoder_Attn(
        image_channels=cfg["output_dim"],
        latent_dim=cfg["hidden_dim"],
        channels=cfg["chann_dec"],
        attn_resolutions_VAE_decoder=cfg["attn_resolutions"],
        start_resolution_VAE_decoder=cfg["start_resolution_decoder"],
        num_res_blocks_VAE_decoder=cfg["num_res_blocks_decoder"],
    )
    model = VQVAEModel(Encoder=encoder, Codebook=codebook, Decoder=decoder).to(device)
    return model, cfg


def load_vqvae_checkpoint(
    ckpt_path: Path,
    device: torch.device,
    config_override: Optional[Dict[str, Any]] = None,
) -> Tuple[VQVAEModel, Dict[str, Any]]:
    """Load vqvae_best.pt (supports both wrapped metadata dicts and raw state_dicts)."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        cfg = ckpt.get("config", VQVAE_DEFAULT_CONFIG)
        if config_override:
            cfg = {**cfg, **config_override}
        model, cfg = build_vqvae(device, cfg)
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model, cfg = build_vqvae(device, config_override)
        model.load_state_dict(ckpt)
    model.eval()
    return model, cfg


def build_forward_diffusion(
    device: torch.device,
    timesteps: int = 96,
    dim: int = 128,
    pred_dim: int = 1,
    max_length: int = 32,
    latent_seq_len: int = 256,
    latent_channels: int = 64,
) -> Tuple[HierarchicalDesignDiffusion_PredictStressStrain, Dict[str, Any]]:
    """Build Phase 3A forward diffusion model (dynamic (C, H*W) latent -> 32-pt stress curve)."""
    embed_dim_position = int(latent_channels)
    cond_dim = int(embed_dim_position + latent_channels)  # 128 when C=64
    cfg = {
        "timesteps": int(timesteps),
        "dim": int(dim),
        "pred_dim": int(pred_dim),
        "max_length": int(max_length),
        "max_text_len": int(latent_seq_len),
        "cond_dim": int(cond_dim),
        "text_embed_dim": int(latent_channels),
        "embed_dim_position": int(embed_dim_position),
        "pos_emb": False,
        "pos_emb_fourier": True,
        "pos_emb_fourier_add": False,  # Concatenates Fourier PE -> effective text_embed_dim = 2*C
        "loss_type": 0,
        "add_z_loss": False,
    }
    model = HierarchicalDesignDiffusion_PredictStressStrain(
        timesteps=cfg["timesteps"],
        dim=cfg["dim"],
        pred_dim=cfg["pred_dim"],
        loss_type=cfg["loss_type"],
        padding_idx=0,
        cond_dim=cfg["cond_dim"],
        text_embed_dim=cfg["text_embed_dim"],
        embed_dim_position=cfg["embed_dim_position"],
        max_text_len=cfg["max_text_len"],
        max_length=cfg["max_length"],
        pos_emb=cfg["pos_emb"],
        pos_emb_fourier=cfg["pos_emb_fourier"],
        pos_emb_fourier_add=cfg["pos_emb_fourier_add"],
        device=str(device),
        add_z_loss=cfg["add_z_loss"],
        loss_z_factor=1.0,
        VAE=None,
    ).to(device)

    # Upstream HierarchicalDesignDiffusion_PredictStressStrain sets OneD_Unet.max_text_len = max_length (32),
    # which would silently truncate conditioning tokens beyond 32. Restore full latent_seq_len (e.g. 256)
    # so the PerceiverResampler attends over the entire HxW microstructure token grid.
    unet = model.imagen.unets[0]
    if unet.max_text_len != cfg["max_text_len"]:
        unet.max_text_len = cfg["max_text_len"]
        unet.null_text_embed = nn.Parameter(
            torch.randn(1, cfg["max_text_len"], cfg["cond_dim"], device=device)
        )
    return model, cfg


def build_inverse_diffusion(
    device: torch.device,
    timesteps: int = 96,
    dim: int = 128,
    pred_dim: int = 64,
    max_length: int = 256,
    stress_seq_len: int = 32,
    cond_base_dim: int = 16,
) -> Tuple[HierarchicalDesignDiffusion, Dict[str, Any]]:
    """Build Phase 3B inverse diffusion model (32-pt stress curve -> dynamic (C, H*W) latent)."""
    embed_dim_position = int(cond_base_dim)
    cond_dim = int(embed_dim_position + cond_base_dim)  # 32
    cfg = {
        "timesteps": int(timesteps),
        "dim": int(dim),
        "pred_dim": int(pred_dim),
        "max_length": int(max_length),
        "max_text_len": int(stress_seq_len),
        "cond_dim": int(cond_dim),
        "text_embed_dim": int(embed_dim_position),
        "embed_dim_position": int(embed_dim_position),
        "pos_emb": False,
        "pos_emb_fourier": True,
        "pos_emb_fourier_add": True,  # Adds Fourier PE -> text_embed_dim = cond_base_dim
        "loss_type": 0,
        "add_z_loss": False,
    }
    model = HierarchicalDesignDiffusion(
        timesteps=cfg["timesteps"],
        dim=cfg["dim"],
        pred_dim=cfg["pred_dim"],
        loss_type=cfg["loss_type"],
        padding_idx=0,
        cond_dim=cfg["cond_dim"],
        text_embed_dim=cfg["text_embed_dim"],
        embed_dim_position=cfg["embed_dim_position"],
        max_text_len=cfg["max_text_len"],
        max_length=cfg["max_length"],
        pos_emb=cfg["pos_emb"],
        pos_emb_fourier=cfg["pos_emb_fourier"],
        pos_emb_fourier_add=cfg["pos_emb_fourier_add"],
        device=str(device),
        add_z_loss=cfg["add_z_loss"],
        loss_z_factor=1.0,
        VAE=None,
    ).to(device)

    # Align OneD_Unet.max_text_len with stress_seq_len (32) rather than padding to max_length (256)
    unet = model.imagen.unets[0]
    if unet.max_text_len != cfg["max_text_len"]:
        unet.max_text_len = cfg["max_text_len"]
        unet.null_text_embed = nn.Parameter(
            torch.randn(1, cfg["max_text_len"], cfg["cond_dim"], device=device)
        )
    return model, cfg


@torch.no_grad()
def encode_and_cache_latents(
    vqvae: VQVAEModel,
    df: pd.DataFrame,
    dataset_root: Path,
    cache_path: Path,
    vqvae_ckpt_path: Path,
    device: torch.device,
    batch_size: int = 8,
    num_workers: int = 2,
    force_recompute: bool = False,
    use_amp: bool = True,
) -> Dict[str, Any]:
    """Encode all RVEs with frozen VQ-VAE once and cache (N, C, H, W) latents & (N, H, W) indices."""
    cache_path = Path(cache_path)
    ckpt_mtime = float(Path(vqvae_ckpt_path).stat().st_mtime) if Path(vqvae_ckpt_path).exists() else -1.0

    # Infer expected channel count directly from loaded VQ-VAE
    vqvae.eval()
    expected_c = int(getattr(vqvae.codebook, "dim", -1))

    if cache_path.exists() and not force_recompute:
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        z_cached = cached.get("z_quant", None)
        shape_ok = (
            z_cached is not None
            and z_cached.ndim == 4
            and (expected_c <= 0 or z_cached.shape[1] == expected_c)
        )
        if (
            shape_ok
            and len(cached.get("sample_ids", [])) == len(df)
            and cached.get("sample_ids") == df["sample_id"].astype(int).tolist()
            and abs(float(cached.get("vqvae_ckpt_mtime", -2.0)) - ckpt_mtime) < 1e-3
        ):
            print(f"[CACHE] Loaded pre-encoded VQ-VAE latents ({tuple(z_cached.shape)}) from {cache_path}")
            return cached
        print(f"[CACHE] Existing {cache_path.name} is stale or mismatched; recomputing with current VQ-VAE...")

    amp_enabled, amp_dtype, _ = get_amp_config(device, use_amp=use_amp)
    ds = MicrostructureImageDataset(df, dataset_root=dataset_root, augment=False)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))

    z_quant_list: List[torch.Tensor] = []
    indices_list: List[torch.Tensor] = []
    sample_ids_out: List[int] = []

    for imgs, sids in dl:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            z_q, inds = vqvae.encode_z(imgs)
        z_quant_list.append(z_q.detach().cpu().float())
        indices_list.append(inds.detach().cpu().long())
        sample_ids_out.extend(int(s) for s in sids)

    z_quant = torch.cat(z_quant_list, dim=0)  # (N, C, H, W), e.g. (2000, 64, 16, 16)
    indices = torch.cat(indices_list, dim=0)  # (N, H, W), e.g. (2000, 16, 16)
    latent_shape = tuple(int(d) for d in z_quant.shape[1:])  # (C, H, W)
    payload = {
        "z_quant": z_quant,
        "indices": indices,
        "latent_shape": latent_shape,
        "vqvae_hidden_dim": int(z_quant.shape[1]),
        "sample_ids": sample_ids_out,
        "vqvae_ckpt_path": str(vqvae_ckpt_path),
        "vqvae_ckpt_mtime": ckpt_mtime,
    }
    atomic_torch_save(payload, cache_path)
    print(f"[OK] Cached VQ-VAE latents z_quant={tuple(z_quant.shape)}, indices={tuple(indices.shape)} -> {cache_path}")
    return payload
