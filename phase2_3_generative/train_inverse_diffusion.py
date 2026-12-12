"""Phase 3B: Inverse Diffusion Microstructure Designer (32-pt Stress Curve -> 512x512 0D-3D RVE).

Trains the 1D U-Net cross-attention diffusion model (`HierarchicalDesignDiffusion`)
to generate discrete VQ-VAE latent maps conditioned on target 32-point compressive
stress-strain curves, then decodes multi-candidate de novo 0D-3D microstructures
for unseen held-out test curves and high-toughness/high-stiffness Pareto targets.

Outputs in `models_dir` (default: /content/drive/MyDrive/0D_3D_Composites/phase2_3_models/):
  - inverse_diffusion_best.pt             : Best EMA checkpoint (+ scalers & config)
  - inverse_diffusion_last.pt             : Resumable latest checkpoint
  - inverse_diffusion_history.csv         : Per-epoch train/val diffusion loss
  - inverse_candidates/images/*.png       : 512x512 RGB composite PNG candidates
  - inverse_candidates/arrays/*.npy       : 512x512x4 uint8 RVE arrays (LAMMPS-ready)
  - inverse_candidates/lammps_inputs/*/   : Pre-generated data.rve + in.compress inputs
  - inverse_candidates/inverse_candidates_manifest.csv
  - fig5_inverse_candidates.png           : Clean white-background target + candidate figure
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
PHASE1_DIR = REPO_ROOT / "phase1_mixed_dim"
for p in (str(SCRIPT_DIR), str(PHASE1_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import dataset_utils as du
import rve_to_lammps as rve_lmp


def _select_inverse_targets(
    df_test: pd.DataFrame,
    test_stresses: np.ndarray,
    max_targets: int = 4,
) -> List[Dict[str, Any]]:
    """Select unseen held-out test curves + high-toughness/high-stiffness Pareto targets."""
    n_test = len(df_test)
    metrics_list = [du.compute_mechanical_metrics(du.STRAIN_GRID, test_stresses[i]) for i in range(n_test)]
    e_vals = np.array([m["youngs_modulus"] for m in metrics_list], dtype=np.float64)
    u_vals = np.array([m["toughness"] for m in metrics_list], dtype=np.float64)

    e_norm = (e_vals - e_vals.min()) / max(e_vals.max() - e_vals.min(), 1e-8)
    u_norm = (u_vals - u_vals.min()) / max(u_vals.max() - u_vals.min(), 1e-8)
    pareto_score = 0.5 * e_norm + 0.5 * u_norm

    targets: List[Dict[str, Any]] = []
    used_idx: set[int] = set()

    # 1. Moderate-toughness unseen test sample (~50th percentile)
    order_u = np.argsort(u_vals)
    idx_med = int(order_u[len(order_u) // 2])
    used_idx.add(idx_med)
    row_m = df_test.iloc[idx_med]
    targets.append(
        {
            "target_name": f"test_mid_id{int(row_m['sample_id'])}",
            "target_type": "unseen_test_mid",
            "source_sample_id": int(row_m["sample_id"]),
            "source_regime": str(row_m["regime"]) if "regime" in df_test.columns else "unknown",
            "curve_mpa": test_stresses[idx_med].copy(),
            "E_target_MPa": float(e_vals[idx_med]),
            "U_target_MJ_m3": float(u_vals[idx_med]),
        }
    )

    # 2. High-stiffness unseen test sample (~85th percentile of E_c)
    if n_test >= 2:
        order_e = np.argsort(e_vals)
        idx_stiff = int(order_e[min(int(0.85 * (n_test - 1)), n_test - 1)])
        if idx_stiff in used_idx:
            idx_stiff = int(order_e[-1])
        used_idx.add(idx_stiff)
        row_s = df_test.iloc[idx_stiff]
        targets.append(
            {
                "target_name": f"test_stiff_id{int(row_s['sample_id'])}",
                "target_type": "unseen_test_high_stiffness",
                "source_sample_id": int(row_s["sample_id"]),
                "source_regime": str(row_s["regime"]) if "regime" in df_test.columns else "unknown",
                "curve_mpa": test_stresses[idx_stiff].copy(),
                "E_target_MPa": float(e_vals[idx_stiff]),
                "U_target_MJ_m3": float(u_vals[idx_stiff]),
            }
        )

    # 3. Top Pareto-optimal unseen held-out test curve (max normalized E_c + U_T)
    idx_pareto = int(np.argmax(pareto_score))
    row_p = df_test.iloc[idx_pareto]
    if idx_pareto not in used_idx and len(targets) < max_targets:
        used_idx.add(idx_pareto)
        targets.append(
            {
                "target_name": f"pareto_test_id{int(row_p['sample_id'])}",
                "target_type": "pareto_heldout_best",
                "source_sample_id": int(row_p["sample_id"]),
                "source_regime": str(row_p["regime"]) if "regime" in df_test.columns else "unknown",
                "curve_mpa": test_stresses[idx_pareto].copy(),
                "E_target_MPa": float(e_vals[idx_pareto]),
                "U_target_MJ_m3": float(u_vals[idx_pareto]),
            }
        )

    # 4. De novo boosted Pareto target (1.15x top Pareto curve for extreme stiffness + toughness)
    if len(targets) < max_targets:
        boosted_curve = (test_stresses[idx_pareto] * 1.15).astype(np.float32)
        m_boost = du.compute_mechanical_metrics(du.STRAIN_GRID, boosted_curve)
        targets.append(
            {
                "target_name": "pareto_denovo_boost115",
                "target_type": "pareto_denovo_synthetic",
                "source_sample_id": -1,
                "source_regime": "pareto_target",
                "curve_mpa": boosted_curve,
                "E_target_MPa": float(m_boost["youngs_modulus"]),
                "U_target_MJ_m3": float(m_boost["toughness"]),
            }
        )

    return targets[:max_targets]


def _load_optional_forward_surrogate(
    models_dir: Path,
    device: torch.device,
    expected_latent_channels: Optional[int] = None,
    expected_latent_seq_len: Optional[int] = None,
) -> Optional[Tuple[torch.nn.Module, du.StressScaler, du.LatentScaler, bool]]:
    fwd_ckpt_path = models_dir / "forward_diffusion_best.pt"
    if not fwd_ckpt_path.exists():
        return None
    ckpt = torch.load(fwd_ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["model_config"]
    use_joint = bool(ckpt.get("use_joint_phi_cond", False))
    exp_ch = (
        int(expected_latent_channels) + (du.PHASE_FEATURE_DIM if use_joint else 0)
        if expected_latent_channels is not None
        else None
    )
    exp_seq = (
        int(expected_latent_seq_len) + (2 if use_joint else 0)
        if expected_latent_seq_len is not None
        else None
    )
    if exp_ch is not None and int(cfg["text_embed_dim"]) != exp_ch:
        print(
            f"[WARN] Skipping stale forward_diffusion_best.pt: cond_channels={cfg['text_embed_dim']} "
            f"!= expected {exp_ch}."
        )
        return None
    if exp_seq is not None and int(cfg["max_text_len"]) != exp_seq:
        print(
            f"[WARN] Skipping stale forward_diffusion_best.pt: cond_seq_len={cfg['max_text_len']} "
            f"!= expected {exp_seq}."
        )
        return None
    model, _ = du.build_forward_diffusion(
        device=device,
        timesteps=cfg["timesteps"],
        dim=cfg["dim"],
        pred_dim=cfg["pred_dim"],
        max_length=cfg["max_length"],
        latent_seq_len=cfg["max_text_len"],
        latent_channels=cfg["text_embed_dim"],
    )
    ok, reason = du.is_state_dict_compatible(ckpt.get("ema_state_dict", {}), model.state_dict())
    if not ok:
        print(f"[WARN] Skipping incompatible forward_diffusion_best.pt ({reason}).")
        return None
    model.load_state_dict(ckpt["ema_state_dict"])
    model.eval()
    s_scaler = du.StressScaler.from_dict(ckpt["stress_scaler"])
    z_scaler = du.LatentScaler.from_dict(ckpt["latent_scaler"])
    return model, s_scaler, z_scaler, use_joint


def render_inverse_candidates_figure(
    targets: List[Dict[str, Any]],
    candidates_by_target: Dict[str, List[Dict[str, Any]]],
    out_path: Path,
) -> None:
    """Save clean white-background fig5_inverse_candidates.png showing targets + candidates."""
    n_rows = len(targets)
    if n_rows == 0:
        return
    n_cands = max(len(candidates_by_target.get(t["target_name"], [])) for t in targets)
    n_cols = 1 + n_cands

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.1 * n_cols + 0.8, 3.0 * n_rows + 0.8), dpi=200)
    fig.patch.set_facecolor("white")
    if n_rows == 1:
        axes = axes[None, :]

    for r_idx, tgt in enumerate(targets):
        tname = tgt["target_name"]
        cands = candidates_by_target.get(tname, [])

        # Column 0: Target stress-strain curve (+ forward surrogate overlays if present)
        ax_curve = axes[r_idx, 0]
        ax_curve.set_facecolor("white")
        ax_curve.plot(
            du.STRAIN_GRID, tgt["curve_mpa"],
            color="#111111", linewidth=2.3, linestyle="-", label="Target $\\sigma(\\varepsilon)$",
        )
        for k, cand in enumerate(cands):
            if cand.get("surrogate_curve") is not None:
                ax_curve.plot(
                    du.STRAIN_GRID, cand["surrogate_curve"],
                    linewidth=1.3, linestyle="--", alpha=0.8, label=f"Cand {k} (fwd)",
                )
        ax_curve.set_xlim(0.0, 0.61)
        ax_curve.grid(True, linestyle="--", alpha=0.35)
        ax_curve.set_title(
            f"{tname}\nE={tgt['E_target_MPa']:.0f} MPa | U={tgt['U_target_MJ_m3']:.0f} MJ/m³",
            fontsize=8.2, fontweight="bold", color="#111111", pad=4,
        )
        ax_curve.set_ylabel("Stress (MPa)", fontsize=8.5, fontweight="bold")
        if r_idx == n_rows - 1:
            ax_curve.set_xlabel("Strain $\\varepsilon$", fontsize=8.5, fontweight="bold")
        ax_curve.legend(fontsize=6.5, frameon=True, facecolor="white", loc="upper left")

        # Columns 1..n_cands: Generated 512x512 4-phase RGB candidates
        for k in range(n_cands):
            ax = axes[r_idx, k + 1]
            ax.set_xticks([])
            ax.set_yticks([])
            if k < len(cands):
                cand = cands[k]
                ax.imshow(cand["quant_rgb"], interpolation="nearest")
                phi_s = (
                    f"φ=[{cand['phi_0d']:.2f},{cand['phi_1d']:.2f},"
                    f"{cand['phi_2d']:.2f},{cand['phi_3d']:.2f}]"
                )
                extra = ""
                if cand.get("surrogate_E_MPa") is not None:
                    extra = f"\nE_fwd={cand['surrogate_E_MPa']:.0f} | R²={cand['surrogate_curve_r2']:.2f}"
                ax.set_title(
                    f"Cand {k} (tot={cand['phi_total']:.2f})\n{phi_s}{extra}",
                    fontsize=7.6, fontweight="bold", color="#111111", pad=4,
                )
            else:
                ax.axis("off")

    legend_handles = [
        mpatches.Patch(color=(1.0, 0.0, 0.0), label="0D Dots"),
        mpatches.Patch(color=(0.0, 1.0, 0.0), label="1D Tubes"),
        mpatches.Patch(color=(0.0, 0.0, 1.0), label="2D Sheets"),
        mpatches.Patch(color=(1.0, 1.0, 0.0), label="3D Flakes"),
        mpatches.Patch(facecolor=(0.0, 0.0, 0.0), edgecolor="#777777", label="Void"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=9.0,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle(
        "Phase 3B Inverse Diffusion — Multi-Candidate De Novo 0D–3D Microstructures (Ready for LAMMPS Verification)",
        fontsize=11.5, fontweight="bold", color="#111111", y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.955])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)


def train_inverse_diffusion(
    dataset_root: Path,
    models_dir: Path,
    master_csv: Optional[Path] = None,
    vqvae_ckpt: Optional[Path] = None,
    epochs: int = 400,
    batch_size: int = 32,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    timesteps: int = 96,
    unet_dim: int = 128,
    stress_norm_mode: str = "signed_log1p",
    stress_log_scale: float = 100.0,
    cond_scale: float = 1.5,
    n_targets: int = 4,
    n_candidates: int = 4,
    candidate_pool_size: int = 24,
    prepare_lammps: bool = True,
    lammps_stride: int = rve_lmp.DEFAULT_STRIDE,
    seed: int = 42,
    use_amp: bool = True,
    resume: bool = True,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Train Phase 3B inverse diffusion designer and export surrogate-selected LAMMPS-ready candidates."""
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

    # 1. Load frozen VQ-VAE and cached discrete latents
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

    z_all = latent_cache["z_quant"]  # (N, C, H, W), e.g. (2000, 64, 16, 16)
    n_total, z_ch, z_h, z_w = z_all.shape
    z_seq_len = z_h * z_w
    z_flat_all = z_all.reshape(n_total, z_ch, z_seq_len)  # (N, C, H*W), e.g. (2000, 64, 256)
    stresses_all = du.parse_stress_column(df["stresses"])  # (N, 32)

    # Fit scalers STRICTLY on train split (zero leakage!)
    latent_scaler = du.LatentScaler().fit(z_flat_all[train_idx])
    stress_scaler = du.StressScaler(mode=stress_norm_mode, log_scale=stress_log_scale).fit(stresses_all[train_idx])

    z_norm_all = latent_scaler.transform(z_flat_all)
    s_norm_all = torch.from_numpy(stress_scaler.transform(stresses_all))

    train_ds = du.LatentStressDataset(z_norm_all[train_idx], s_norm_all[train_idx], split_data["train_ids"])
    val_ds = du.LatentStressDataset(z_norm_all[val_idx], s_norm_all[val_idx], split_data["val_ids"])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # Move VQ-VAE to CPU during diffusion training to free GPU VRAM
    vqvae_cpu = vqvae.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Build 1D U-Net cross-attention inverse diffusion model + EMA
    model, model_cfg = du.build_inverse_diffusion(
        device=device,
        timesteps=timesteps,
        dim=unet_dim,
        pred_dim=z_ch,
        max_length=z_seq_len,
        stress_seq_len=du.NUM_STRAIN_POINTS,
        cond_base_dim=16,
    )
    du.count_parameters(model)

    ema_shadow, _ = du.build_inverse_diffusion(
        device=device,
        timesteps=timesteps,
        dim=unet_dim,
        pred_dim=z_ch,
        max_length=z_seq_len,
        stress_seq_len=du.NUM_STRAIN_POINTS,
        cond_base_dim=16,
    )
    ema = du.ModelEMA(model, ema_shadow, beta=0.995, update_after_step=50)
    # Cache trainable parameter list before ElucidatedImagen.get_unet() swaps ModuleList -> list
    trainable_params = list(model.parameters())
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.05)
    scaler = torch.amp.GradScaler(device.type, enabled=use_scaler)

    best_ckpt_path = models_dir / "inverse_diffusion_best.pt"
    last_ckpt_path = models_dir / "inverse_diffusion_last.pt"
    history_csv_path = models_dir / "inverse_diffusion_history.csv"

    start_epoch = 0
    best_val_loss = float("inf")
    history_rows: List[Dict[str, Any]] = []

    if resume and last_ckpt_path.exists():
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        ok, reason = du.is_state_dict_compatible(ckpt.get("model_state_dict", {}), model.state_dict())
        if ok:
            model.load_state_dict(ckpt["model_state_dict"])
            ema.load_state_dict(ckpt["ema_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if "scheduler_state_dict" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
            if history_csv_path.exists():
                history_rows = pd.read_csv(history_csv_path).to_dict(orient="records")
            print(f"[RESUME] Resuming Inverse Diffusion from epoch {start_epoch}/{epochs} (best_val_loss={best_val_loss:.6f})")
        else:
            print(f"[STALE CHECKPOINT GUARD] Ignoring incompatible {last_ckpt_path.name} ({reason}); starting fresh.")
            for stale_p in (last_ckpt_path, best_ckpt_path, history_csv_path):
                if stale_p.exists():
                    stale_p.unlink()

    print(
        f"[Phase 3B Inverse Diffusion] device={device}, amp={amp_enabled} ({amp_dtype}), "
        f"latent=({z_ch}, {z_h}, {z_w}) -> seq=({z_ch}, {z_seq_len}), "
        f"train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}, "
        f"z_scale={latent_scaler.scale:.4f}, cond_scale={cond_scale}, pool_size={max(candidate_pool_size, n_candidates)}"
    )

    for epoch in range(start_epoch, epochs):
        t0 = time.perf_counter()
        model.train()
        tr_loss_sum = 0.0
        n_batches = 0

        for z_batch, s_batch, _ in train_loader:
            s_cond = s_batch.to(device, non_blocking=True)    # (B, 32)
            z_target = z_batch.to(device, non_blocking=True)  # (B, C, H*W)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                loss = model(s_cond, z_target, unet_number=1)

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
            n_batches += 1

        scheduler.step()
        tr_loss = tr_loss_sum / max(n_batches, 1)

        # Validation diffusion loss using EMA model
        ema.ema_model.eval()
        val_loss_sum = 0.0
        val_n = 0
        with torch.no_grad():
            for z_batch, s_batch, _ in val_loader:
                s_cond = s_batch.to(device, non_blocking=True)
                z_target = z_batch.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    vloss = ema.ema_model(s_cond, z_target, unet_number=1)
                val_loss_sum += float(vloss.item()) * z_batch.shape[0]
                val_n += z_batch.shape[0]

        val_loss = val_loss_sum / max(val_n, 1)
        elapsed = time.perf_counter() - t0
        history_rows.append(
            {
                "epoch": epoch + 1,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "train_loss": round(tr_loss, 6),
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
                f"Epoch {epoch + 1:03d}/{epochs:03d} | tr_loss={tr_loss:.6f} | "
                f"val_loss={val_loss:.6f} | {elapsed:.1f}s{tag}"
            )

    # 3. Surrogate-Guided Oversampling & Top-K Selection for Unseen + Pareto Targets
    best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    eval_model, _ = du.build_inverse_diffusion(
        device=device,
        timesteps=best_ckpt["model_config"]["timesteps"],
        dim=best_ckpt["model_config"]["dim"],
        pred_dim=best_ckpt["model_config"]["pred_dim"],
        max_length=best_ckpt["model_config"]["max_length"],
        stress_seq_len=best_ckpt["model_config"]["max_text_len"],
        cond_base_dim=best_ckpt["model_config"]["embed_dim_position"],
    )
    eval_model.load_state_dict(best_ckpt["ema_state_dict"])
    eval_model.eval()

    vqvae_dec = vqvae_cpu.to(device).eval()
    fwd_surrogate = _load_optional_forward_surrogate(
        models_dir,
        device=device,
        expected_latent_channels=z_ch,
        expected_latent_seq_len=z_seq_len,
    )

    df_test = df.iloc[test_idx].reset_index(drop=True)
    targets = _select_inverse_targets(df_test, stresses_all[test_idx], max_targets=n_targets)

    cand_root = models_dir / "inverse_candidates"
    cand_img_dir = cand_root / "images"
    cand_arr_dir = cand_root / "arrays"
    cand_lmp_dir = cand_root / "lammps_inputs"
    for d in (cand_root, cand_img_dir, cand_arr_dir):
        d.mkdir(parents=True, exist_ok=True)
    if prepare_lammps:
        cand_lmp_dir.mkdir(parents=True, exist_ok=True)

    n_pool = max(int(candidate_pool_size), int(n_candidates))
    # Multi-scale CFG ladder pushes high-stiffness targets out of low-stiffness dominant modes
    cfg_ladder = [
        round(max(1.0, cond_scale * 0.8), 2),
        round(cond_scale, 2),
        round(cond_scale * 1.6, 2),
        round(cond_scale * 2.5, 2),
    ]

    manifest_rows: List[Dict[str, Any]] = []
    candidates_by_target: Dict[str, List[Dict[str, Any]]] = {}

    with torch.no_grad():
        for tgt in targets:
            tname = tgt["target_name"]
            c_one = torch.from_numpy(stress_scaler.transform(tgt["curve_mpa"][None, :])).to(device)

            # 3A. Sample oversampled pool of n_pool latent candidates across CFG ladder & ODE/churn diversity
            z_gen_chunks: List[torch.Tensor] = []
            pool_cfg_scales: List[float] = []
            base_per_tier = n_pool // len(cfg_ladder)
            rem = n_pool - base_per_tier * len(cfg_ladder)
            orig_hp_inv = eval_model.imagen.hparams[0]

            try:
                for tier_i, cs in enumerate(cfg_ladder):
                    tier_n = base_per_tier + (1 if tier_i < rem else 0)
                    if tier_n <= 0:
                        continue
                    # Alternate clean deterministic ODE (S_churn=0) and mild stochastic churn for diversity
                    eval_model.imagen.hparams[0] = orig_hp_inv._replace(
                        S_churn=0.0 if (tier_i % 2 == 0) else 20.0
                    )
                    for b_start in range(0, tier_n, 6):
                        b_cnt = min(6, tier_n - b_start)
                        c_b = c_one.repeat(b_cnt, 1)
                        z_b_norm = eval_model.sample(c_b, stop_at_unet_number=1, cond_scale=cs)
                        z_gen_chunks.append(z_b_norm)
                        pool_cfg_scales.extend([cs] * b_cnt)
            finally:
                eval_model.imagen.hparams[0] = orig_hp_inv

            z_gen_norm = torch.cat(z_gen_chunks, dim=0)  # (n_pool, C, H*W)
            z_gen = latent_scaler.inverse_transform(z_gen_norm).reshape(n_pool, z_ch, z_h, z_w)

            # 3B. Snap to VQ-VAE codebook & decode in VRAM-safe micro-batches of 2
            imgs_chunks: List[torch.Tensor] = []
            z_snap_chunks: List[torch.Tensor] = []
            for d_start in range(0, n_pool, 2):
                d_end = min(d_start + 2, n_pool)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    im_c, zs_c = vqvae_dec.decode_snapped(z_gen[d_start:d_end])
                imgs_chunks.append(im_c.float().cpu())
                z_snap_chunks.append(zs_c.float().cpu())
            imgs_hat = torch.cat(imgs_chunks, dim=0)
            z_snapped = torch.cat(z_snap_chunks, dim=0)
            imgs_01 = du.unscale_image(imgs_hat).permute(0, 2, 3, 1).numpy()

            # 3C. Channel-calibrated percolation-preserving decoding across all n_pool candidates
            decoded_rves = [du.rgb_01_to_rve_4ch(imgs_01[k]) for k in range(n_pool)]
            decoded_rgbs = [du.rve_4ch_to_rgb_uint8(arr) for arr in decoded_rves]
            decoded_phis = [du.phase_fractions_from_rve(arr) for arr in decoded_rves]

            # Raw RGB & soft phase excess diagnostic across the pool
            soft_p995_pool = np.array(
                [np.quantile(du.decompose_rgb_to_soft_phases(imgs_01[k]).reshape(-1, 4), 0.995, axis=0) for k in range(n_pool)]
            )
            phi_pool_arr = np.asarray(decoded_phis, dtype=np.float64)

            # 3D. Score ALL n_pool candidates with upgraded Phase 3A DDIM ODE surrogate
            surrogate_curves = None
            pool_surr_e = np.full(n_pool, np.nan, dtype=np.float64)
            pool_surr_u = np.full(n_pool, np.nan, dtype=np.float64)
            pool_surr_r2 = np.full(n_pool, np.nan, dtype=np.float64)
            pool_scores = np.zeros(n_pool, dtype=np.float64)

            if fwd_surrogate is not None:
                fwd_model, fwd_s_scaler, fwd_z_scaler, fwd_use_joint = fwd_surrogate
                z_snap_flat = z_snapped.reshape(n_pool, z_ch, z_seq_len)
                z_snap_norm = fwd_z_scaler.transform(z_snap_flat)
                if fwd_use_joint:
                    phi_t = torch.from_numpy(phi_pool_arr.astype(np.float32))
                    fwd_cond_all = du.build_forward_cond_tensor(z_snap_norm, phi_t)
                else:
                    fwd_cond_all = z_snap_norm

                orig_hp_f = fwd_model.imagen.hparams[0]
                fwd_model.imagen.hparams[0] = orig_hp_f._replace(S_churn=0.0)
                try:
                    draws_f = []
                    for _ in range(5):
                        batch_out = []
                        for f_start in range(0, n_pool, 12):
                            f_end = min(f_start + 12, n_pool)
                            out_fwd_norm = fwd_model.sample(
                                fwd_cond_all[f_start:f_end].to(device),
                                stop_at_unet_number=1,
                                cond_scale=1.0,
                            )
                            batch_out.append(
                                fwd_s_scaler.inverse_transform(
                                    out_fwd_norm.squeeze(1).detach().cpu().float().numpy()
                                )
                            )
                        draws_f.append(np.concatenate(batch_out, axis=0))
                    surrogate_curves = np.mean(np.stack(draws_f, axis=0), axis=0)
                finally:
                    fwd_model.imagen.hparams[0] = orig_hp_f

                e_tgt = max(float(tgt["E_target_MPa"]), 0.0)
                u_tgt = max(float(tgt["U_target_MJ_m3"]), 0.0)
                for k in range(n_pool):
                    sm = du.compute_mechanical_metrics(du.STRAIN_GRID, surrogate_curves[k])
                    se = max(float(sm["youngs_modulus"]), 0.0)
                    su = max(float(sm["toughness"]), 0.0)
                    sr2 = float(du.safe_r2(tgt["curve_mpa"], surrogate_curves[k]))
                    pool_surr_e[k] = se
                    pool_surr_u[k] = su
                    pool_surr_r2[k] = sr2

                    err_log_e = abs(np.log((se + 10.0) / (e_tgt + 10.0)))
                    err_log_u = abs(np.log((su + 10.0) / (u_tgt + 10.0)))
                    r2_pen = 0.25 * (1.0 - float(np.clip(sr2, -1.0, 1.0))) if np.isfinite(sr2) else 0.5
                    empty_pen = 10.0 if float(phi_pool_arr[k].sum()) < 0.02 else 0.0
                    pool_scores[k] = err_log_e + err_log_u + r2_pen + empty_pen
                selected_indices = np.argsort(pool_scores)[:n_candidates].tolist()
            else:
                # Fallback if no Phase 3A surrogate exists: prefer non-empty diverse candidates
                non_empty = [k for k in range(n_pool) if float(phi_pool_arr[k].sum()) >= 0.02]
                selected_indices = (non_empty + list(range(n_pool)))[:n_candidates]

            print(
                f"[Target {tname}] E_tgt={tgt['E_target_MPa']:.1f} MPa, U_tgt={tgt['U_target_MJ_m3']:.1f} MJ/m^3 | "
                f"pool={n_pool}: max_raw_excess(0D..3D)={np.round(soft_p995_pool.max(axis=0), 3).tolist()}, "
                f"max_phi2d={phi_pool_arr[:,2].max():.4f}, max_phi3d={phi_pool_arr[:,3].max():.4f}"
            )
            if fwd_surrogate is not None:
                sel_e_str = [round(float(pool_surr_e[idx]), 1) for idx in selected_indices]
                sel_u_str = [round(float(pool_surr_u[idx]), 1) for idx in selected_indices]
                print(
                    f"  Pool E_surr=[{np.nanmin(pool_surr_e):.1f}..{np.nanmax(pool_surr_e):.1f}] MPa -> "
                    f"Selected Top-{n_candidates}: E_surr={sel_e_str}, U_surr={sel_u_str}"
                )

            # 3E. Export Top-K Selected Candidates
            cand_list: List[Dict[str, Any]] = []
            for rank_idx, k in enumerate(selected_indices):
                rve_4ch = decoded_rves[k]
                quant_rgb = decoded_rgbs[k]
                phi = decoded_phis[k]

                stem = f"{tname}_cand{rank_idx:02d}"
                img_rel = f"images/{stem}.png"
                arr_rel = f"arrays/{stem}.npy"
                Image.fromarray(quant_rgb, mode="RGB").save(cand_root / img_rel, format="PNG")
                np.save(cand_root / arr_rel, rve_4ch)

                lmp_rel = ""
                if prepare_lammps and np.count_nonzero(rve_4ch) > 0:
                    lmp_out = cand_lmp_dir / stem
                    try:
                        rve_lmp.rve_to_lammps(
                            rve_4ch=rve_4ch,
                            out_dir=lmp_out,
                            stride=lammps_stride,
                            vel_seed=rve_lmp.DEFAULT_VEL_SEED + 5000 + len(manifest_rows),
                            run_lammps=False,
                        )
                        lmp_rel = f"lammps_inputs/{stem}"
                    except ValueError:
                        lmp_rel = ""

                surr_e = round(float(pool_surr_e[k]), 4) if np.isfinite(pool_surr_e[k]) else None
                surr_u = round(float(pool_surr_u[k]), 4) if np.isfinite(pool_surr_u[k]) else None
                surr_r2 = round(float(pool_surr_r2[k]), 5) if np.isfinite(pool_surr_r2[k]) else None
                surr_curve = surrogate_curves[k] if surrogate_curves is not None else None

                rec = {
                    "target_name": tname,
                    "target_type": tgt["target_type"],
                    "source_sample_id": tgt["source_sample_id"],
                    "candidate_idx": rank_idx,
                    "pool_size": n_pool,
                    "cfg_scale_used": pool_cfg_scales[k],
                    "surrogate_selection_score": round(float(pool_scores[k]), 5) if fwd_surrogate is not None else None,
                    "microstructure": img_rel,
                    "rve_array": arr_rel,
                    "lammps_input_dir": lmp_rel,
                    "phi_0d": round(float(phi[0]), 6),
                    "phi_1d": round(float(phi[1]), 6),
                    "phi_2d": round(float(phi[2]), 6),
                    "phi_3d": round(float(phi[3]), 6),
                    "phi_total": round(float(phi.sum()), 6),
                    "E_target_MPa": round(tgt["E_target_MPa"], 4),
                    "U_target_MJ_m3": round(tgt["U_target_MJ_m3"], 4),
                    "surrogate_E_MPa": surr_e,
                    "surrogate_U_MJ_m3": surr_u,
                    "surrogate_curve_r2": surr_r2,
                    "target_stresses": "[" + ", ".join(f"{float(v):.6e}" for v in tgt["curve_mpa"]) + "]",
                }
                manifest_rows.append(rec)
                cand_list.append({**rec, "quant_rgb": quant_rgb, "surrogate_curve": surr_curve})

            candidates_by_target[tname] = cand_list

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_csv = cand_root / "inverse_candidates_manifest.csv"
    manifest_df.to_csv(manifest_csv, index=False)

    fig_path = models_dir / "fig5_inverse_candidates.png"
    render_inverse_candidates_figure(targets=targets, candidates_by_target=candidates_by_target, out_path=fig_path)

    summary = {
        "checkpoint": str(best_ckpt_path),
        "best_val_loss": round(float(best_val_loss), 6),
        "n_targets": len(targets),
        "n_candidates_per_target": n_candidates,
        "candidate_pool_size": n_pool,
        "total_candidates_exported": len(manifest_df),
        "candidates_dir": str(cand_root),
        "manifest_csv": str(manifest_csv),
        "figure_path": str(fig_path),
    }
    du.atomic_json_save(summary, models_dir / "inverse_generation_summary.json")

    print("\n=== Phase 3B Inverse Diffusion Complete ===")
    print(f"  Best val loss       : {best_val_loss:.6f}")
    print(f"  Saved best model    : {best_ckpt_path}")
    print(f"  Exported candidates : {len(manifest_df)} (top-{n_candidates} from pool={n_pool}/target) -> {cand_root}")
    print(f"  Saved figure        : {fig_path}")
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 3B: Train Inverse Diffusion microstructure designer.")
    parser.add_argument("--dataset-root", type=Path, default=Path("/content/drive/MyDrive/0D_3D_Composites/phase1_dataset"))
    parser.add_argument("--models-dir", type=Path, default=Path("/content/drive/MyDrive/0D_3D_Composites/phase2_3_models"))
    parser.add_argument("--master-csv", type=Path, default=None)
    parser.add_argument("--vqvae-ckpt", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--timesteps", type=int, default=96)
    parser.add_argument("--unet-dim", type=int, default=128)
    parser.add_argument("--stress-norm", type=str, choices=("signed_log1p", "linear"), default="signed_log1p")
    parser.add_argument("--cond-scale", type=float, default=1.5)
    parser.add_argument("--n-targets", type=int, default=4)
    parser.add_argument("--n-candidates", type=int, default=4)
    parser.add_argument("--candidate-pool-size", type=int, default=24)
    parser.add_argument("--no-prepare-lammps", action="store_true")
    parser.add_argument("--lammps-stride", type=int, default=rve_lmp.DEFAULT_STRIDE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    train_inverse_diffusion(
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
        cond_scale=args.cond_scale,
        n_targets=args.n_targets,
        n_candidates=args.n_candidates,
        candidate_pool_size=args.candidate_pool_size,
        prepare_lammps=not args.no_prepare_lammps,
        lammps_stride=args.lammps_stride,
        seed=args.seed,
        use_amp=not args.no_amp,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
