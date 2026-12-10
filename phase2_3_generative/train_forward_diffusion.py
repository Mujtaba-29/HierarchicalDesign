"""Phase 3A: Forward Diffusion Property Predictor (VQ-VAE Latent -> 32-pt Stress Curve).

Encodes all RVEs into discrete VQ-VAE latent tokens (`vqvae_best.pt`, cached in
`vqvae_latents.pt`) and trains the 1D U-Net conditional diffusion model
(`HierarchicalDesignDiffusion_PredictStressStrain`) on the shared stratified
80/10/10 split (`split_indices.json`).

Outputs in `models_dir` (default: /content/drive/MyDrive/0D_3D_Composites/phase2_3_models/):
  - forward_diffusion_best.pt    : Best EMA checkpoint (+ scalers & model config)
  - forward_diffusion_last.pt    : Resumable latest checkpoint
  - forward_diffusion_history.csv: Per-epoch train/val diffusion loss
  - forward_test_metrics.json    : Held-out full-curve R^2, E_c parity R^2, U_T parity R^2
  - test_forward_predictions.csv : Per-sample unseen test predictions & properties
  - fig4_forward_parity.png      : Clean white-background 3-panel parity & curve figure
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import dataset_utils as du


from random import random as _py_random
import torch.nn.functional as F
from einops import reduce as _einops_reduce


def _encode_forward_text_embeds(model: torch.nn.Module, x_cond: torch.Tensor) -> torch.Tensor:
    """Run HierarchicalDesignDiffusion_PredictStressStrain's conditioning encoder (permute + Fourier PE)."""
    x = torch.permute(x_cond, (0, 2, 1))
    if model.pos_emb:
        pos_matrix_i_ = model.pos_matrix_i.repeat(x.shape[0], 1, 1).to(device=x.device)
        pos_emb_x = torch.squeeze(model.pos_emb_x(pos_matrix_i_), 1)
        x = torch.cat((x, pos_emb_x), 2)
    if model.pos_emb_fourier:
        pos_fourier_xy = model.p_enc_1d(x)
        if model.pos_emb_fourier_add:
            x = x + pos_fourier_xy
        else:
            x = torch.cat((x, pos_fourier_xy), 2)
    return x


def _signed_log1p_torch(x: torch.Tensor, scale: float = 100.0) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x) / scale)


def _compute_forward_physics_loss(
    model: torch.nn.Module,
    x_cond: torch.Tensor,
    s_target: torch.Tensor,
    stress_scaler: du.StressScaler,
    strain_grid_t: torch.Tensor,
    aux_elastic_pts_weight: float = 0.50,
    aux_modulus_weight: float = 0.35,
    aux_toughness_weight: float = 0.25,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute Karras EDM denoising loss + noise-weighted auxiliary elastic slope (E_c) & toughness (U_T) loss on x0_hat.

    Mirrors ElucidatedImagen.forward() on unet_number=1 without mutating upstream Diffusion.py,
    yielding exact EDM loss plus differentiable physical supervision on denoised curves x0_hat.
    """
    imagen = model.imagen
    unet = imagen.get_unet(1)
    hp = imagen.hparams[0]
    bsz = s_target.shape[0]

    text_embeds = _encode_forward_text_embeds(model, x_cond)
    text_masks = torch.any(text_embeds != 0.0, dim=-1)

    sigmas = imagen.noise_distribution(hp.P_mean, hp.P_std, bsz).to(s_target.device)
    padded_sigmas = imagen.right_pad_dims_to_datatype(sigmas)
    noise = torch.randn_like(s_target.float())
    noised_images = s_target.float() + padded_sigmas * noise

    unet_kwargs: Dict[str, Any] = dict(
        sigma_data=hp.sigma_data,
        text_embeds=text_embeds,
        text_mask=text_masks,
        cond_images=None,
        lowres_noise_times=None,
        lowres_cond_img=None,
        cond_drop_prob=imagen.cond_drop_prob,
    )

    if getattr(unet, "self_cond", False) and model.training and _py_random() < 0.5:
        with torch.no_grad():
            pred_x0_sc = imagen.preconditioned_network_forward(
                unet.forward, noised_images, sigmas, **unet_kwargs
            ).detach()
        unet_kwargs = {**unet_kwargs, "self_cond": pred_x0_sc}

    denoised_x0 = imagen.preconditioned_network_forward(
        unet.forward, noised_images, sigmas, **unet_kwargs
    )  # (B, 1, 32)

    # 1. Primary Karras EDM weighted MSE loss
    per_elem_mse = F.mse_loss(denoised_x0, s_target.float(), reduction="none")
    per_sample_mse = _einops_reduce(per_elem_mse, "b ... -> b", "mean")
    edm_loss = (per_sample_mse * imagen.loss_weight(hp.sigma_data, sigmas)).mean()

    # Low/mid-noise reliability weight w(sigma) in (0, 1] so huge noise steps do not destabilize physics terms
    sigma_data_sq = float(hp.sigma_data) ** 2
    phys_w = sigma_data_sq / (sigmas.float().pow(2) + sigma_data_sq)  # (B,)

    # 2. Auxiliary normalized elastic-regime curve MSE (points 0..6, eps in [0.00, 0.12])
    elastic_mse = F.mse_loss(denoised_x0[:, :, :7], s_target.float()[:, :, :7], reduction="none").mean(dim=(1, 2))
    loss_elastic_pts = (elastic_mse * phys_w).mean()

    # 3. Differentiable physical Young's modulus E_c & Toughness U_T on denoised x0_hat
    pred_mpa = stress_scaler.inverse_transform_torch(denoised_x0.squeeze(1).clamp(-1.25, 1.25))  # (B, 32)
    true_mpa = stress_scaler.inverse_transform_torch(s_target.squeeze(1))                        # (B, 32)

    pred_corr = pred_mpa - pred_mpa[:, :1]
    true_corr = true_mpa - true_mpa[:, :1]

    # Zero-intercept elastic slope on eps <= 0.10 (first 6 points: k=0..5)
    e_sub = strain_grid_t[:6]  # (6,)
    e_denom = torch.dot(e_sub, e_sub).clamp_min(1e-8)
    e_hat = (pred_corr[:, :6] * e_sub.unsqueeze(0)).sum(dim=-1) / e_denom
    e_true = (true_corr[:, :6] * e_sub.unsqueeze(0)).sum(dim=-1) / e_denom

    loss_e_vec = F.smooth_l1_loss(
        _signed_log1p_torch(e_hat, scale=100.0),
        _signed_log1p_torch(e_true, scale=100.0),
        reduction="none",
    )
    loss_e = (loss_e_vec * phys_w).mean()

    # Differentiable trapezoid integral for compressive toughness U_T
    u_hat = torch.trapezoid(F.relu(pred_corr), strain_grid_t, dim=-1)
    u_true = torch.trapezoid(F.relu(true_corr), strain_grid_t, dim=-1)
    loss_u_vec = F.smooth_l1_loss(
        _signed_log1p_torch(u_hat, scale=100.0),
        _signed_log1p_torch(u_true, scale=100.0),
        reduction="none",
    )
    loss_u = (loss_u_vec * phys_w).mean()

    total_loss = (
        edm_loss
        + aux_elastic_pts_weight * loss_elastic_pts
        + aux_modulus_weight * loss_e
        + aux_toughness_weight * loss_u
    )
    parts = {
        "edm": float(edm_loss.item()),
        "aux_e": float(loss_e.item()),
        "aux_u": float(loss_u.item()),
    }
    return total_loss, parts


def _sample_forward_predictions(
    model: torch.nn.Module,
    cond_tensors: torch.Tensor,
    stress_scaler: du.StressScaler,
    device: torch.device,
    batch_size: int = 32,
    n_ensemble: int = 5,
    cond_scale: float = 1.0,
    ddim_ode: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample 32-point stress curves using deterministic DDIM/EDM 2nd-order ODE ensemble averaging.

    Setting `ddim_ode=True` zeroes `S_churn` in ElucidatedImagen during evaluation so each of the
    `n_ensemble` draws integrates the clean deterministic Karras ODE (eliminating stochastic churn
    noise on the initial elastic slope) and averages across ensemble seeds.

    Returns (mean_stresses_mpa, std_stresses_mpa), each of shape (N, 32).
    """
    model.eval()
    n = cond_tensors.shape[0]
    draws: List[np.ndarray] = []

    orig_hp = model.imagen.hparams[0]
    if ddim_ode:
        model.imagen.hparams[0] = orig_hp._replace(S_churn=0.0)

    try:
        with torch.no_grad():
            for _ in range(max(n_ensemble, 1)):
                preds_batches: List[np.ndarray] = []
                for start in range(0, n, batch_size):
                    end = min(start + batch_size, n)
                    x_cond = cond_tensors[start:end].to(device)
                    out_norm = model.sample(
                        x_cond,
                        stop_at_unet_number=1,
                        cond_scale=cond_scale,
                    )
                    # out_norm shape: (B, 1, 32) -> (B, 32)
                    out_np = out_norm.squeeze(1).detach().cpu().float().numpy()
                    out_mpa = stress_scaler.inverse_transform(out_np)
                    preds_batches.append(out_mpa)
                draws.append(np.concatenate(preds_batches, axis=0))
    finally:
        model.imagen.hparams[0] = orig_hp

    stack = np.stack(draws, axis=0)  # (n_ensemble, N, 32)
    mean_mpa = stack.mean(axis=0)
    std_mpa = stack.std(axis=0) if stack.shape[0] > 1 else np.zeros_like(mean_mpa)
    return mean_mpa, std_mpa


def render_forward_parity_figure(
    pred_df: pd.DataFrame,
    true_curves: np.ndarray,
    pred_curves: np.ndarray,
    std_curves: np.ndarray,
    metrics: Dict[str, Any],
    out_path: Path,
) -> None:
    """Save clean white-background 3-panel fig4_forward_parity.png."""
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2), dpi=200)
    fig.patch.set_facecolor("white")

    order_colors = {1: "#1f77b4", 2: "#2ca02c", 3: "#ff7f0e", 4: "#d62728"}
    order_labels = {1: "Pure (1D)", 2: "Binary (2-phase)", 3: "Ternary (3-phase)", 4: "Quaternary (0D–3D)"}
    orders = (
        pred_df["regime_order"].astype(int).values
        if "regime_order" in pred_df.columns
        else np.ones(len(pred_df), dtype=int)
    )

    # Panel A: Young's Modulus E_c Parity
    ax_e = axes[0]
    ax_e.set_facecolor("white")
    e_true = pred_df["E_true_MPa"].values
    e_pred = pred_df["E_pred_MPa"].values
    for ord_k in sorted(set(orders.tolist())):
        m = orders == ord_k
        ax_e.scatter(
            e_true[m], e_pred[m],
            s=28, alpha=0.82, edgecolors="white", linewidth=0.4,
            color=order_colors.get(ord_k, "#444444"),
            label=order_labels.get(ord_k, f"Order {ord_k}"),
        )
    e_lim = max(float(np.max(e_true)), float(np.max(e_pred)), 1.0) * 1.08
    ax_e.plot([0, e_lim], [0, e_lim], "k--", linewidth=1.2, alpha=0.75, label="Ideal y = x")
    ax_e.set_xlim(0, e_lim)
    ax_e.set_ylim(0, e_lim)
    ax_e.set_xlabel(r"LAMMPS Ground-Truth $E_c$ (MPa)", fontsize=10, fontweight="bold")
    ax_e.set_ylabel(r"Forward Diffusion Predicted $E_c$ (MPa)", fontsize=10, fontweight="bold")
    ax_e.set_title(
        f"(a) Compressive Modulus $E_c$ Parity\n$R^2$ = {metrics['youngs_modulus_r2']:.4f} | ρ = {metrics['youngs_modulus_spearman']:.3f}",
        fontsize=10.5, fontweight="bold", pad=6,
    )
    ax_e.grid(True, linestyle="--", alpha=0.35)
    ax_e.legend(fontsize=7.8, frameon=True, facecolor="white", framealpha=0.9, loc="upper left")

    # Panel B: Compressive Toughness U_T Parity
    ax_u = axes[1]
    ax_u.set_facecolor("white")
    u_true = pred_df["U_true_MJ_m3"].values
    u_pred = pred_df["U_pred_MJ_m3"].values
    for ord_k in sorted(set(orders.tolist())):
        m = orders == ord_k
        ax_u.scatter(
            u_true[m], u_pred[m],
            s=28, alpha=0.82, edgecolors="white", linewidth=0.4,
            color=order_colors.get(ord_k, "#444444"),
            label=order_labels.get(ord_k, f"Order {ord_k}"),
        )
    u_lim = max(float(np.max(u_true)), float(np.max(u_pred)), 1.0) * 1.08
    ax_u.plot([0, u_lim], [0, u_lim], "k--", linewidth=1.2, alpha=0.75, label="Ideal y = x")
    ax_u.set_xlim(0, u_lim)
    ax_u.set_ylim(0, u_lim)
    ax_u.set_xlabel(r"LAMMPS Ground-Truth Toughness $U_T$ (MJ/m$^3$)", fontsize=10, fontweight="bold")
    ax_u.set_ylabel(r"Forward Diffusion Predicted $U_T$ (MJ/m$^3$)", fontsize=10, fontweight="bold")
    ax_u.set_title(
        f"(b) Compressive Toughness $U_T$ Parity\n$R^2$ = {metrics['toughness_r2']:.4f} | ρ = {metrics['toughness_spearman']:.3f}",
        fontsize=10.5, fontweight="bold", pad=6,
    )
    ax_u.grid(True, linestyle="--", alpha=0.35)

    # Panel C: Representative Unseen Test Curves (Low, Medium, High, Peak)
    ax_c = axes[2]
    ax_c.set_facecolor("white")
    n_test = len(pred_df)
    sort_by_u = np.argsort(u_true)
    pick_q = [0.15, 0.45, 0.75, 0.95] if n_test >= 4 else np.linspace(0, 1, n_test)
    pick_idx = sorted(set(int(sort_by_u[min(int(q * (n_test - 1)), n_test - 1)]) for q in pick_q))
    curve_colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]

    for c_i, idx in enumerate(pick_idx[:4]):
        col = curve_colors[c_i % len(curve_colors)]
        lbl = str(pred_df.iloc[idx]["regime"])
        sid = int(pred_df.iloc[idx]["sample_id"])
        ax_c.plot(du.STRAIN_GRID, true_curves[idx], color=col, linewidth=2.0, linestyle="-", label=f"GT #{sid} ({lbl})")
        ax_c.plot(du.STRAIN_GRID, pred_curves[idx], color=col, linewidth=1.8, linestyle="--", marker="o", markersize=2.3)
        if np.any(std_curves[idx] > 0):
            ax_c.fill_between(
                du.STRAIN_GRID,
                pred_curves[idx] - std_curves[idx],
                pred_curves[idx] + std_curves[idx],
                color=col, alpha=0.14,
            )
    ax_c.set_xlim(0.0, 0.61)
    ax_c.set_xlabel(r"Engineering Compressive Strain $\varepsilon$", fontsize=10, fontweight="bold")
    ax_c.set_ylabel(r"Compressive Stress $\sigma_{\mathrm{corr}}$ (MPa)", fontsize=10, fontweight="bold")
    ax_c.set_title(
        f"(c) Unseen Test Curves (Solid=GT, Dashed=Pred)\nFull-Curve $R^2$ = {metrics['full_curve_r2']:.4f}",
        fontsize=10.5, fontweight="bold", pad=6,
    )
    ax_c.grid(True, linestyle="--", alpha=0.35)
    ax_c.legend(fontsize=7.3, frameon=True, facecolor="white", framealpha=0.9, loc="upper left")

    fig.suptitle(
        f"Phase 3A Forward Diffusion Property Predictor — Held-Out Test Set (N={len(pred_df)}, {metrics['n_ensemble']}-Sample DDIM Ensemble)",
        fontsize=12.0, fontweight="bold", color="#111111", y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)


def train_forward_diffusion(
    dataset_root: Path,
    models_dir: Path,
    master_csv: Optional[Path] = None,
    vqvae_ckpt: Optional[Path] = None,
    epochs: int = 350,
    batch_size: int = 32,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    timesteps: int = 96,
    unet_dim: int = 128,
    stress_norm_mode: str = "signed_log1p",
    stress_log_scale: float = 100.0,
    n_ensemble: int = 5,
    aux_elastic_pts_weight: float = 0.50,
    aux_modulus_weight: float = 0.35,
    aux_toughness_weight: float = 0.25,
    ddim_ode: bool = True,
    seed: int = 42,
    use_amp: bool = True,
    resume: bool = True,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Train Phase 3A forward diffusion model with joint latent+phase conditioning & physics-auxiliary loss."""
    du.seed_everything(seed)
    device = device or du.get_device()
    amp_enabled, amp_dtype, use_scaler = du.get_amp_config(device, use_amp=use_amp)

    dataset_root = Path(dataset_root)
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    master_csv = Path(master_csv) if master_csv else (dataset_root / "dataset_master.csv")
    split_json = models_dir / "split_indices.json"
    vqvae_ckpt = Path(vqvae_ckpt) if vqvae_ckpt else (models_dir / "vqvae_best.pt")

    df, split_data = du.create_or_load_splits(master_csv, split_json, seed=seed)
    train_idx = split_data["train_idx"]
    val_idx = split_data["val_idx"]
    test_idx = split_data["test_idx"]

    # 1. Pre-encode & cache discrete VQ-VAE latents for all RVEs
    vqvae, _ = du.load_vqvae_checkpoint(vqvae_ckpt, device=device)
    cache_path = models_dir / "vqvae_latents.pt"
    latent_cache = du.encode_and_cache_latents(
        vqvae=vqvae,
        df=df,
        dataset_root=dataset_root,
        cache_path=cache_path,
        vqvae_ckpt_path=vqvae_ckpt,
        device=device,
        batch_size=8,
        use_amp=use_amp,
    )
    del vqvae
    if device.type == "cuda":
        torch.cuda.empty_cache()

    z_all = latent_cache["z_quant"]  # (N, C, H, W), e.g. (2000, 64, 16, 16)
    n_total, z_ch, z_h, z_w = z_all.shape
    z_seq_len = z_h * z_w
    z_flat_all = z_all.reshape(n_total, z_ch, z_seq_len)  # (N, C, H*W), e.g. (2000, 64, 256)
    stresses_all = du.parse_stress_column(df["stresses"])  # (N, 32)
    phi_4d_all = torch.from_numpy(
        df[["phi_0d", "phi_1d", "phi_2d", "phi_3d"]].to_numpy(dtype=np.float32)
    )  # (N, 4)

    # Fit scalers STRICTLY on train split (zero leakage!)
    latent_scaler = du.LatentScaler().fit(z_flat_all[train_idx])
    stress_scaler = du.StressScaler(mode=stress_norm_mode, log_scale=stress_log_scale).fit(stresses_all[train_idx])

    z_norm_all = latent_scaler.transform(z_flat_all)
    # Joint conditioning: (N, C+6, H*W+2) combining VQ-VAE latents + explicit 4D/6D phase fractions + global pooled mean/std
    cond_all = du.build_forward_cond_tensor(z_norm_all, phi_4d_all)  # (N, 70, 258)
    cond_ch, cond_seq_len = int(cond_all.shape[1]), int(cond_all.shape[2])
    s_norm_all = torch.from_numpy(stress_scaler.transform(stresses_all))

    train_ds = du.LatentStressDataset(cond_all[train_idx], s_norm_all[train_idx], split_data["train_ids"])
    val_ds = du.LatentStressDataset(cond_all[val_idx], s_norm_all[val_idx], split_data["val_ids"])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # 2. Build 1D U-Net conditional forward diffusion model + EMA
    model, model_cfg = du.build_forward_diffusion(
        device=device,
        timesteps=timesteps,
        dim=unet_dim,
        pred_dim=1,
        max_length=du.NUM_STRAIN_POINTS,
        latent_seq_len=cond_seq_len,
        latent_channels=cond_ch,
    )
    du.count_parameters(model)

    ema_shadow, _ = du.build_forward_diffusion(
        device=device,
        timesteps=timesteps,
        dim=unet_dim,
        pred_dim=1,
        max_length=du.NUM_STRAIN_POINTS,
        latent_seq_len=cond_seq_len,
        latent_channels=cond_ch,
    )
    ema = du.ModelEMA(model, ema_shadow, beta=0.995, update_after_step=50)
    # Cache trainable parameter list before ElucidatedImagen.get_unet() swaps ModuleList -> list
    trainable_params = list(model.parameters())
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.05)
    scaler = torch.amp.GradScaler(device.type, enabled=use_scaler)
    strain_grid_t = torch.from_numpy(du.STRAIN_GRID).to(device=device, dtype=torch.float32)

    best_ckpt_path = models_dir / "forward_diffusion_best.pt"
    last_ckpt_path = models_dir / "forward_diffusion_last.pt"
    history_csv_path = models_dir / "forward_diffusion_history.csv"

    start_epoch = 0
    best_val_loss = float("inf")
    history_rows: List[Dict[str, Any]] = []

    if resume and last_ckpt_path.exists():
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        ok, reason = du.is_state_dict_compatible(ckpt.get("model_state_dict", {}), model.state_dict())
        if ok and bool(ckpt.get("use_joint_phi_cond", False)):
            model.load_state_dict(ckpt["model_state_dict"])
            ema.load_state_dict(ckpt["ema_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if "scheduler_state_dict" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
            if history_csv_path.exists():
                history_rows = pd.read_csv(history_csv_path).to_dict(orient="records")
            print(f"[RESUME] Resuming Forward Diffusion from epoch {start_epoch}/{epochs} (best_val_loss={best_val_loss:.6f})")
        else:
            print(f"[STALE CHECKPOINT GUARD] Ignoring incompatible {last_ckpt_path.name} ({reason}); starting fresh.")
            for stale_p in (last_ckpt_path, best_ckpt_path, history_csv_path):
                if stale_p.exists():
                    stale_p.unlink()

    print(
        f"[Phase 3A Forward Diffusion] device={device}, amp={amp_enabled} ({amp_dtype}), "
        f"latent=({z_ch}, {z_h}, {z_w}) -> joint_cond=({cond_ch}, {cond_seq_len}), "
        f"aux_weights=(pts={aux_elastic_pts_weight}, E={aux_modulus_weight}, U={aux_toughness_weight}), "
        f"ddim_ode={ddim_ode} (n_ensemble={n_ensemble}), "
        f"train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}"
    )

    for epoch in range(start_epoch, epochs):
        t0 = time.perf_counter()
        model.train()
        tr_loss_sum = 0.0
        tr_edm_sum = 0.0
        tr_e_sum = 0.0
        tr_u_sum = 0.0
        n_batches = 0

        for cond_batch, s_batch, _ in train_loader:
            cond_batch = cond_batch.to(device, non_blocking=True)            # (B, C+6, H*W+2)
            s_target = s_batch.unsqueeze(1).to(device, non_blocking=True)    # (B, 1, 32)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                loss, parts = _compute_forward_physics_loss(
                    model=model,
                    x_cond=cond_batch,
                    s_target=s_target,
                    stress_scaler=stress_scaler,
                    strain_grid_t=strain_grid_t,
                    aux_elastic_pts_weight=aux_elastic_pts_weight,
                    aux_modulus_weight=aux_modulus_weight,
                    aux_toughness_weight=aux_toughness_weight,
                )

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()

            ema.update()
            tr_loss_sum += float(loss.item())
            tr_edm_sum += parts["edm"]
            tr_e_sum += parts["aux_e"]
            tr_u_sum += parts["aux_u"]
            n_batches += 1

        scheduler.step()
        tr_loss = tr_loss_sum / max(n_batches, 1)
        tr_edm = tr_edm_sum / max(n_batches, 1)
        tr_e = tr_e_sum / max(n_batches, 1)
        tr_u = tr_u_sum / max(n_batches, 1)

        # Validation physics-augmented loss using EMA model
        ema.ema_model.eval()
        val_loss_sum = 0.0
        val_n = 0
        with torch.no_grad():
            for cond_batch, s_batch, _ in val_loader:
                cond_batch = cond_batch.to(device, non_blocking=True)
                s_target = s_batch.unsqueeze(1).to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    vloss, _ = _compute_forward_physics_loss(
                        model=ema.ema_model,
                        x_cond=cond_batch,
                        s_target=s_target,
                        stress_scaler=stress_scaler,
                        strain_grid_t=strain_grid_t,
                        aux_elastic_pts_weight=aux_elastic_pts_weight,
                        aux_modulus_weight=aux_modulus_weight,
                        aux_toughness_weight=aux_toughness_weight,
                    )
                val_loss_sum += float(vloss.item()) * cond_batch.shape[0]
                val_n += cond_batch.shape[0]

        val_loss = val_loss_sum / max(val_n, 1)
        elapsed = time.perf_counter() - t0
        history_rows.append(
            {
                "epoch": epoch + 1,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "train_loss": round(tr_loss, 6),
                "train_edm": round(tr_edm, 6),
                "train_aux_e": round(tr_e, 6),
                "train_aux_u": round(tr_u, 6),
                "val_loss": round(val_loss, 6),
                "epoch_sec": round(elapsed, 2),
            }
        )
        pd.DataFrame(history_rows).to_csv(history_csv_path, index=False)

        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
            du.atomic_torch_save(
                {
                    "epoch": epoch,
                    "best_val_loss": best_val_loss,
                    "model_config": model_cfg,
                    "latent_shape": [int(z_ch), int(z_h), int(z_w)],
                    "use_joint_phi_cond": True,
                    "cond_channels": cond_ch,
                    "cond_seq_len": cond_seq_len,
                    "stress_scaler": stress_scaler.to_dict(),
                    "latent_scaler": latent_scaler.to_dict(),
                    "vqvae_ckpt": str(vqvae_ckpt),
                    "split_seed": seed,
                    "model_state_dict": model.state_dict(),
                    "ema_state_dict": ema.ema_model.state_dict(),
                },
                best_ckpt_path,
            )

        if (epoch + 1) % 10 == 0 or (epoch + 1) == epochs or improved:
            du.atomic_torch_save(
                {
                    "epoch": epoch,
                    "best_val_loss": best_val_loss,
                    "model_config": model_cfg,
                    "latent_shape": [int(z_ch), int(z_h), int(z_w)],
                    "use_joint_phi_cond": True,
                    "cond_channels": cond_ch,
                    "cond_seq_len": cond_seq_len,
                    "stress_scaler": stress_scaler.to_dict(),
                    "latent_scaler": latent_scaler.to_dict(),
                    "model_state_dict": model.state_dict(),
                    "ema_state_dict": ema.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                },
                last_ckpt_path,
            )

        if (epoch + 1) % 10 == 0 or epoch == start_epoch or improved or (epoch + 1) == epochs:
            tag = " *BEST*" if improved else ""
            print(
                f"Epoch {epoch + 1:03d}/{epochs:03d} | tr={tr_loss:.5f} (edm={tr_edm:.5f}, E={tr_e:.4f}, U={tr_u:.4f}) | "
                f"val={val_loss:.5f} | {elapsed:.1f}s{tag}"
            )

    # 3. Evaluate Best EMA Checkpoint on Unseen Held-Out Test Set (5-sample DDIM/EDM ODE ensemble)
    best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    eval_model, _ = du.build_forward_diffusion(
        device=device,
        timesteps=best_ckpt["model_config"]["timesteps"],
        dim=best_ckpt["model_config"]["dim"],
        pred_dim=best_ckpt["model_config"]["pred_dim"],
        max_length=best_ckpt["model_config"]["max_length"],
        latent_seq_len=best_ckpt["model_config"]["max_text_len"],
        latent_channels=best_ckpt["model_config"]["text_embed_dim"],
    )
    eval_model.load_state_dict(best_ckpt["ema_state_dict"])
    eval_model.eval()

    df_test = df.iloc[test_idx].reset_index(drop=True)
    true_curves = stresses_all[test_idx]  # (N_test, 32)
    pred_curves, std_curves = _sample_forward_predictions(
        model=eval_model,
        cond_tensors=cond_all[test_idx],
        stress_scaler=stress_scaler,
        device=device,
        batch_size=batch_size,
        n_ensemble=n_ensemble,
        cond_scale=1.0,
        ddim_ode=ddim_ode,
    )

    pred_rows: List[Dict[str, Any]] = []
    e_true_list, e_pred_list = [], []
    u_true_list, u_pred_list = [], []
    per_curve_r2_list = []

    for i in range(len(df_test)):
        m_true = du.compute_mechanical_metrics(du.STRAIN_GRID, true_curves[i])
        m_pred = du.compute_mechanical_metrics(du.STRAIN_GRID, pred_curves[i])
        cr2 = du.safe_r2(true_curves[i], pred_curves[i])

        e_true_list.append(m_true["youngs_modulus"])
        e_pred_list.append(m_pred["youngs_modulus"])
        u_true_list.append(m_true["toughness"])
        u_pred_list.append(m_pred["toughness"])
        per_curve_r2_list.append(cr2)

        row = df_test.iloc[i]
        pred_rows.append(
            {
                "sample_id": int(row["sample_id"]),
                "regime": str(row["regime"]) if "regime" in df_test.columns else "unknown",
                "regime_order": int(row["regime_order"]) if "regime_order" in df_test.columns else 1,
                "phi_0d": float(row["phi_0d"]),
                "phi_1d": float(row["phi_1d"]),
                "phi_2d": float(row["phi_2d"]),
                "phi_3d": float(row["phi_3d"]),
                "phi_total": float(row["phi_total"]),
                "E_true_MPa": round(m_true["youngs_modulus"], 4),
                "E_pred_MPa": round(m_pred["youngs_modulus"], 4),
                "U_true_MJ_m3": round(m_true["toughness"], 4),
                "U_pred_MJ_m3": round(m_pred["toughness"], 4),
                "curve_r2": round(cr2, 5) if np.isfinite(cr2) else float("nan"),
                "stresses_true": "[" + ", ".join(f"{float(v):.6e}" for v in true_curves[i]) + "]",
                "stresses_pred": "[" + ", ".join(f"{float(v):.6e}" for v in pred_curves[i]) + "]",
                "stresses_std": "[" + ", ".join(f"{float(v):.6e}" for v in std_curves[i]) + "]",
            }
        )

    pred_df = pd.DataFrame(pred_rows)
    pred_csv_path = models_dir / "test_forward_predictions.csv"
    pred_df.to_csv(pred_csv_path, index=False)

    e_true_arr, e_pred_arr = np.asarray(e_true_list), np.asarray(e_pred_list)
    u_true_arr, u_pred_arr = np.asarray(u_true_list), np.asarray(u_pred_list)

    e_rho = float(spearmanr(e_true_arr, e_pred_arr).statistic) if len(e_true_arr) >= 2 else float("nan")
    u_rho = float(spearmanr(u_true_arr, u_pred_arr).statistic) if len(u_true_arr) >= 2 else float("nan")

    test_metrics: Dict[str, Any] = {
        "n_test": int(len(df_test)),
        "n_ensemble": int(n_ensemble),
        "ddim_ode": bool(ddim_ode),
        "use_joint_phi_cond": True,
        "full_curve_r2": round(du.safe_r2(true_curves, pred_curves), 5),
        "per_curve_median_r2": round(float(np.nanmedian(per_curve_r2_list)), 5),
        "full_curve_rmse_MPa": round(float(np.sqrt(np.mean((true_curves - pred_curves) ** 2))), 4),
        "youngs_modulus_r2": round(du.safe_r2(e_true_arr, e_pred_arr), 5),
        "youngs_modulus_log10_r2": round(
            du.safe_r2(np.log10(np.maximum(e_true_arr, 0.0) + 1.0), np.log10(np.maximum(e_pred_arr, 0.0) + 1.0)),
            5,
        ),
        "youngs_modulus_mae_MPa": round(float(np.mean(np.abs(e_true_arr - e_pred_arr))), 4),
        "youngs_modulus_spearman": round(e_rho, 4) if np.isfinite(e_rho) else 0.0,
        "toughness_r2": round(du.safe_r2(u_true_arr, u_pred_arr), 5),
        "toughness_log10_r2": round(
            du.safe_r2(np.log10(np.maximum(u_true_arr, 0.0) + 1.0), np.log10(np.maximum(u_pred_arr, 0.0) + 1.0)),
            5,
        ),
        "toughness_mae_MJ_m3": round(float(np.mean(np.abs(u_true_arr - u_pred_arr))), 4),
        "toughness_spearman": round(u_rho, 4) if np.isfinite(u_rho) else 0.0,
        "checkpoint": str(best_ckpt_path),
    }
    du.atomic_json_save(test_metrics, models_dir / "forward_test_metrics.json")

    fig_path = models_dir / "fig4_forward_parity.png"
    render_forward_parity_figure(
        pred_df=pred_df,
        true_curves=true_curves,
        pred_curves=pred_curves,
        std_curves=std_curves,
        metrics=test_metrics,
        out_path=fig_path,
    )

    print("\n=== Phase 3A Forward Diffusion Held-Out Test Metrics ===")
    print(f"  Full-curve R^2       : {test_metrics['full_curve_r2']:.5f} (median per-curve R^2 = {test_metrics['per_curve_median_r2']:.5f})")
    print(f"  Young's modulus R^2  : {test_metrics['youngs_modulus_r2']:.5f} (log10 R^2 = {test_metrics['youngs_modulus_log10_r2']:.5f}, rho = {test_metrics['youngs_modulus_spearman']:.3f})")
    print(f"  Toughness R^2        : {test_metrics['toughness_r2']:.5f} (log10 R^2 = {test_metrics['toughness_log10_r2']:.5f}, rho = {test_metrics['toughness_spearman']:.3f})")
    print(f"  Saved best model     : {best_ckpt_path}")
    print(f"  Saved predictions    : {pred_csv_path}")
    print(f"  Saved parity figure  : {fig_path}")
    return test_metrics


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 3A: Train Forward Diffusion property predictor.")
    parser.add_argument("--dataset-root", type=Path, default=Path("/content/drive/MyDrive/0D_3D_Composites/phase1_dataset"))
    parser.add_argument("--models-dir", type=Path, default=Path("/content/drive/MyDrive/0D_3D_Composites/phase2_3_models"))
    parser.add_argument("--master-csv", type=Path, default=None)
    parser.add_argument("--vqvae-ckpt", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=350)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--timesteps", type=int, default=96)
    parser.add_argument("--unet-dim", type=int, default=128)
    parser.add_argument("--stress-norm", type=str, choices=("signed_log1p", "linear"), default="signed_log1p")
    parser.add_argument("--n-ensemble", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    train_forward_diffusion(
        dataset_root=args.dataset_root,
        models_dir=args.models_dir,
        master_csv=args.master_csv,
        vqvae_ckpt=args.vqvae_ckpt,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        timesteps=args.timesteps,
        unet_dim=args.unet_dim,
        stress_norm_mode=args.stress_norm,
        n_ensemble=args.n_ensemble,
        seed=args.seed,
        use_amp=not args.no_amp,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
