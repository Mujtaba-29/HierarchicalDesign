"""Phase 2: Discrete VQ-VAE Microstructure Tokenizer for 512x512 0D-3D RVEs.

Trains the HierarchicalDesign attention VQ-VAE (16-channel 8x8 latent grid,
128-entry cosine-similarity codebook) using the shared stratified 80/10/10 split
(`split_indices.json`), AMP bf16/fp16 on L4/A100 GPUs, and crash-resume support.

Outputs in `models_dir` (default: /content/drive/MyDrive/0D_3D_Composites/phase2_3_models/):
  - vqvae_best.pt                 : Best validation checkpoint (+ config & metrics)
  - vqvae_last.pt                 : Resumable latest epoch checkpoint
  - vqvae_history.csv             : Per-epoch train/val loss & reconstruction metrics
  - vqvae_test_metrics.json       : Held-out test MSE, PSNR, SSIM, delta_phi_0d..3d
  - fig3_vqvae_reconstruction.png : Clean white-background held-out comparison figure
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
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import dataset_utils as du


def _select_diverse_indices(df_test: pd.DataFrame, max_samples: int = 8) -> List[int]:
    """Pick up to 8 diverse held-out test positions spanning pure and hybrid regimes."""
    if len(df_test) <= max_samples:
        return list(range(len(df_test)))

    preferred = [
        "pure_0d",
        "pure_1d",
        "pure_2d",
        "pure_3d",
        "binary_0d_2d",
        "binary_1d_2d",
        "ternary_0d_1d_2d",
        "quaternary_0d_1d_2d_3d",
    ]
    chosen: List[int] = []
    if "regime" in df_test.columns:
        regimes = df_test["regime"].astype(str).tolist()
        for pref in preferred:
            for pos, r in enumerate(regimes):
                if r == pref and pos not in chosen:
                    chosen.append(pos)
                    break
    for pos in range(len(df_test)):
        if len(chosen) >= max_samples:
            break
        if pos not in chosen:
            chosen.append(pos)
    return chosen[:max_samples]


@torch.no_grad()
def evaluate_vqvae(
    model: nn.Module,
    loader: DataLoader,
    df_split: pd.DataFrame,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    num_codebook_vectors: int = 128,
    collect_visual_positions: Optional[List[int]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Evaluate MSE, PSNR, SSIM, codebook usage, and delta_phi_0d..3d on a split."""
    model.eval()
    mse_01_list: List[float] = []
    mse_m11_list: List[float] = []
    ssim_list: List[float] = []
    delta_phi_rows: List[np.ndarray] = []
    used_codes: List[np.ndarray] = []

    vis_set = set(collect_visual_positions or [])
    visuals: Dict[int, Dict[str, Any]] = {}
    offset = 0

    for imgs, sids in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            x_hat, indices, _ = model(imgs)

        x_hat_f = x_hat.float()
        imgs_f = imgs.float()
        x_true_01 = du.unscale_image(imgs_f)
        x_pred_01 = du.unscale_image(x_hat_f)

        per_mse_01 = ((x_true_01 - x_pred_01) ** 2).mean(dim=(1, 2, 3)).cpu().numpy()
        per_mse_m11 = ((imgs_f - x_hat_f) ** 2).mean(dim=(1, 2, 3)).cpu().numpy()
        per_ssim = du.compute_ssim_batch(x_true_01, x_pred_01).cpu().numpy()

        mse_01_list.extend(per_mse_01.tolist())
        mse_m11_list.extend(per_mse_m11.tolist())
        ssim_list.extend(per_ssim.tolist())
        used_codes.append(indices.detach().cpu().numpy().ravel())

        x_true_np = x_true_01.permute(0, 2, 3, 1).cpu().numpy()
        x_pred_np = x_pred_01.permute(0, 2, 3, 1).cpu().numpy()
        ind_np = indices.detach().cpu().numpy()

        for b in range(imgs.shape[0]):
            pos = offset + b
            rve_true = du.rgb_01_to_rve_4ch(x_true_np[b])
            rve_pred = du.rgb_01_to_rve_4ch(x_pred_np[b])
            phi_true = du.phase_fractions_from_rve(rve_true)
            phi_pred = du.phase_fractions_from_rve(rve_pred)
            dphi = np.abs(phi_pred - phi_true)
            delta_phi_rows.append(dphi)

            if pos in vis_set:
                row = df_split.iloc[pos]
                visuals[pos] = {
                    "pos": pos,
                    "sample_id": int(sids[b]),
                    "regime": str(row["regime"]) if "regime" in df_split.columns else "sample",
                    "gt_rgb": x_true_np[b],
                    "rec_rgb": x_pred_np[b],
                    "quant_rgb": du.rve_4ch_to_rgb_uint8(rve_pred),
                    "code_map": ind_np[b],
                    "mse_01": float(per_mse_01[b]),
                    "ssim": float(per_ssim[b]),
                    "phi_true": phi_true,
                    "phi_pred": phi_pred,
                    "dphi_mean": float(dphi.mean()),
                }
        offset += imgs.shape[0]

    mean_mse_01 = float(np.mean(mse_01_list))
    psnr_db = float(10.0 * np.log10(1.0 / max(mean_mse_01, 1e-12)))
    dphi_mat = np.vstack(delta_phi_rows)  # (N, 4)
    unique_codes = int(len(np.unique(np.concatenate(used_codes)))) if used_codes else 0

    metrics: Dict[str, Any] = {
        "n_samples": len(mse_01_list),
        "mse_01": round(mean_mse_01, 6),
        "mse_neg1_1": round(float(np.mean(mse_m11_list)), 6),
        "psnr_db": round(psnr_db, 3),
        "ssim": round(float(np.mean(ssim_list)), 5),
        "codebook_active_codes": unique_codes,
        "codebook_utilization_pct": round(100.0 * unique_codes / float(num_codebook_vectors), 2),
        "delta_phi_mae": {
            "phi_0d": round(float(dphi_mat[:, 0].mean()), 6),
            "phi_1d": round(float(dphi_mat[:, 1].mean()), 6),
            "phi_2d": round(float(dphi_mat[:, 2].mean()), 6),
            "phi_3d": round(float(dphi_mat[:, 3].mean()), 6),
            "overall_mean": round(float(dphi_mat.mean()), 6),
        },
        "delta_phi_rmse": {
            "phi_0d": round(float(np.sqrt(np.mean(dphi_mat[:, 0] ** 2))), 6),
            "phi_1d": round(float(np.sqrt(np.mean(dphi_mat[:, 1] ** 2))), 6),
            "phi_2d": round(float(np.sqrt(np.mean(dphi_mat[:, 2] ** 2))), 6),
            "phi_3d": round(float(np.sqrt(np.mean(dphi_mat[:, 3] ** 2))), 6),
        },
    }
    ordered_visuals = [visuals[p] for p in (collect_visual_positions or []) if p in visuals]
    return metrics, ordered_visuals


def render_vqvae_figure(
    visuals: List[Dict[str, Any]],
    metrics: Dict[str, Any],
    out_path: Path,
    num_codebook_vectors: int = 128,
) -> None:
    """Save clean white-background fig3_vqvae_reconstruction.png for held-out test samples."""
    n = len(visuals)
    if n == 0:
        return

    fig, axes = plt.subplots(4, n, figsize=(2.45 * n + 0.8, 10.2), dpi=200)
    fig.patch.set_facecolor("white")
    if n == 1:
        axes = axes[:, None]

    row_labels = [
        "Ground Truth\n(512×512 RGB)",
        "VQ-VAE Recon\n(Continuous RGB)",
        "Decoded 4-Phase\n(LAMMPS-Ready)",
        "Discrete Codebook\n(8×8 Token Map)",
    ]

    for col, item in enumerate(visuals):
        ax0, ax1, ax2, ax3 = axes[0, col], axes[1, col], axes[2, col], axes[3, col]
        ax0.imshow(np.clip(item["gt_rgb"], 0.0, 1.0), interpolation="nearest")
        ax1.imshow(np.clip(item["rec_rgb"], 0.0, 1.0), interpolation="nearest")
        ax2.imshow(item["quant_rgb"], interpolation="nearest")
        im_code = ax3.imshow(
            item["code_map"], cmap="viridis", vmin=0, vmax=num_codebook_vectors - 1, interpolation="nearest"
        )

        short_regime = item["regime"].replace("quaternary_", "quat_").replace("ternary_", "tern_").replace("binary_", "bin_")
        ax0.set_title(
            f"ID {item['sample_id']} ({short_regime})\nSSIM={item['ssim']:.3f} | MSE={item['mse_01']:.4f}",
            fontsize=8.0,
            fontweight="bold",
            color="#111111",
            pad=5,
        )
        ax2.set_xlabel(
            f"mean |Δφ| = {item['dphi_mean']:.4f}",
            fontsize=7.5,
            color="#222222",
            labelpad=3,
        )
        for ax in (ax0, ax1, ax2, ax3):
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#cccccc")
                sp.set_linewidth(0.8)

    for r_idx, r_lbl in enumerate(row_labels):
        axes[r_idx, 0].set_ylabel(r_lbl, fontsize=9.0, fontweight="bold", color="#111111", labelpad=8)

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
        bbox_to_anchor=(0.5, 0.012),
    )

    dphi = metrics["delta_phi_mae"]
    fig.suptitle(
        f"Phase 2 VQ-VAE Held-Out Test Reconstructions (N={metrics['n_samples']})  |  "
        f"MSE={metrics['mse_01']:.4f}, SSIM={metrics['ssim']:.4f}, PSNR={metrics['psnr_db']:.1f} dB, "
        f"MAE Δφ=[{dphi['phi_0d']:.4f}, {dphi['phi_1d']:.4f}, {dphi['phi_2d']:.4f}, {dphi['phi_3d']:.4f}]",
        fontsize=10.5,
        fontweight="bold",
        color="#111111",
        y=0.985,
    )
    fig.tight_layout(rect=[0.01, 0.045, 0.99, 0.945])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)


def train_vqvae(
    dataset_root: Path,
    models_dir: Path,
    master_csv: Optional[Path] = None,
    epochs: int = 80,
    batch_size: int = 12,
    lr: float = 2e-4,
    weight_decay: float = 1e-4,
    seed: int = 42,
    num_workers: int = 2,
    use_amp: bool = True,
    resume: bool = True,
    device: Optional[torch.device] = None,
    vqvae_config_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """End-to-end Phase 2 VQ-VAE training, held-out test evaluation, and figure export."""
    du.seed_everything(seed)
    device = device or du.get_device()
    amp_enabled, amp_dtype, use_scaler = du.get_amp_config(device, use_amp=use_amp)

    dataset_root = Path(dataset_root)
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    master_csv = Path(master_csv) if master_csv else (dataset_root / "dataset_master.csv")
    split_json = models_dir / "split_indices.json"

    df, split_data = du.create_or_load_splits(master_csv, split_json, seed=seed)
    df_train = df.iloc[split_data["train_idx"]].reset_index(drop=True)
    df_val = df.iloc[split_data["val_idx"]].reset_index(drop=True)
    df_test = df.iloc[split_data["test_idx"]].reset_index(drop=True)

    train_ds = du.MicrostructureImageDataset(df_train, dataset_root, augment=True)
    val_ds = du.MicrostructureImageDataset(df_val, dataset_root, augment=False)
    test_ds = du.MicrostructureImageDataset(df_test, dataset_root, augment=False)

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)

    model, cfg = du.build_vqvae(device, config=vqvae_config_override)
    du.count_parameters(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.05)
    scaler = torch.amp.GradScaler(device.type, enabled=use_scaler)
    mse_loss = nn.MSELoss()

    best_ckpt_path = models_dir / "vqvae_best.pt"
    last_ckpt_path = models_dir / "vqvae_last.pt"
    history_csv_path = models_dir / "vqvae_history.csv"

    start_epoch = 0
    best_val_loss = float("inf")
    history_rows: List[Dict[str, Any]] = []

    if resume and last_ckpt_path.exists():
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        if history_csv_path.exists():
            history_rows = pd.read_csv(history_csv_path).to_dict(orient="records")
        print(f"[RESUME] Resuming VQ-VAE from epoch {start_epoch}/{epochs} (best_val_loss={best_val_loss:.6f})")

    print(
        f"[Phase 2 VQ-VAE] device={device}, amp={amp_enabled} ({amp_dtype}), "
        f"train={len(df_train)}, val={len(df_val)}, test={len(df_test)}, bs={batch_size}"
    )

    for epoch in range(start_epoch, epochs):
        t0 = time.perf_counter()
        model.train()
        tr_total_loss = 0.0
        tr_recon_loss = 0.0
        tr_commit_loss = 0.0
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"VQ-VAE Ep {epoch + 1}/{epochs}", leave=False)
        for imgs, _ in pbar:
            imgs = imgs.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                x_hat, _, commit_loss = model(imgs)
                recon_loss = mse_loss(x_hat, imgs)
                loss = recon_loss + commit_loss

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            tr_total_loss += float(loss.item())
            tr_recon_loss += float(recon_loss.item())
            tr_commit_loss += float(commit_loss.item())
            n_batches += 1

        scheduler.step()
        tr_total_loss /= max(n_batches, 1)
        tr_recon_loss /= max(n_batches, 1)
        tr_commit_loss /= max(n_batches, 1)

        # Validation pass
        model.eval()
        val_total_loss = 0.0
        val_recon_loss = 0.0
        val_ssim_sum = 0.0
        val_n = 0
        with torch.no_grad():
            for imgs, _ in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    x_hat, _, commit_loss = model(imgs)
                    recon_loss = mse_loss(x_hat, imgs)
                    loss = recon_loss + commit_loss
                bs_cur = imgs.shape[0]
                val_total_loss += float(loss.item()) * bs_cur
                val_recon_loss += float(recon_loss.item()) * bs_cur
                val_ssim_sum += float(
                    du.compute_ssim_batch(du.unscale_image(imgs.float()), du.unscale_image(x_hat.float())).sum().item()
                )
                val_n += bs_cur

        val_total_loss /= max(val_n, 1)
        val_recon_loss /= max(val_n, 1)
        val_ssim = val_ssim_sum / max(val_n, 1)
        elapsed = time.perf_counter() - t0

        row_log = {
            "epoch": epoch + 1,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": round(tr_total_loss, 6),
            "train_recon_mse": round(tr_recon_loss, 6),
            "train_commit_loss": round(tr_commit_loss, 6),
            "val_loss": round(val_total_loss, 6),
            "val_recon_mse": round(val_recon_loss, 6),
            "val_ssim": round(val_ssim, 5),
            "epoch_sec": round(elapsed, 2),
        }
        history_rows.append(row_log)
        pd.DataFrame(history_rows).to_csv(history_csv_path, index=False)

        improved = val_recon_loss < best_val_loss
        if improved:
            best_val_loss = val_recon_loss
            du.atomic_torch_save(
                {
                    "epoch": epoch,
                    "best_val_loss": best_val_loss,
                    "val_ssim": val_ssim,
                    "config": cfg,
                    "split_seed": seed,
                    "model_state_dict": model.state_dict(),
                },
                best_ckpt_path,
            )

        du.atomic_torch_save(
            {
                "epoch": epoch,
                "best_val_loss": best_val_loss,
                "config": cfg,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
            },
            last_ckpt_path,
        )

        tag = " *BEST*" if improved else ""
        print(
            f"Epoch {epoch + 1:03d}/{epochs:03d} | "
            f"tr_loss={tr_total_loss:.5f} (recon={tr_recon_loss:.5f}) | "
            f"val_recon={val_recon_loss:.5f} val_ssim={val_ssim:.4f} | {elapsed:.1f}s{tag}"
        )

    # Load best checkpoint and evaluate on the held-out test set
    best_model, best_cfg = du.load_vqvae_checkpoint(best_ckpt_path, device=device)
    vis_positions = _select_diverse_indices(df_test, max_samples=8)
    test_metrics, visuals = evaluate_vqvae(
        model=best_model,
        loader=test_loader,
        df_split=df_test,
        device=device,
        amp_enabled=amp_enabled,
        amp_dtype=amp_dtype,
        num_codebook_vectors=int(best_cfg["num_codebook_vectors"]),
        collect_visual_positions=vis_positions,
    )
    test_metrics["checkpoint"] = str(best_ckpt_path)
    du.atomic_json_save(test_metrics, models_dir / "vqvae_test_metrics.json")

    fig_path = models_dir / "fig3_vqvae_reconstruction.png"
    render_vqvae_figure(
        visuals=visuals,
        metrics=test_metrics,
        out_path=fig_path,
        num_codebook_vectors=int(best_cfg["num_codebook_vectors"]),
    )

    print("\n=== Phase 2 VQ-VAE Held-Out Test Metrics ===")
    print(f"  MSE ([0,1])          : {test_metrics['mse_01']:.6f}")
    print(f"  PSNR (dB)            : {test_metrics['psnr_db']:.2f}")
    print(f"  SSIM                 : {test_metrics['ssim']:.5f}")
    print(f"  Codebook utilization : {test_metrics['codebook_active_codes']}/{best_cfg['num_codebook_vectors']} ({test_metrics['codebook_utilization_pct']:.1f}%)")
    print(f"  MAE delta_phi        : {test_metrics['delta_phi_mae']}")
    print(f"  Saved best model     : {best_ckpt_path}")
    print(f"  Saved figure         : {fig_path}")
    return test_metrics


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 2: Train discrete VQ-VAE on 512x512 0D-3D RVEs.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("/content/drive/MyDrive/0D_3D_Composites/phase1_dataset"),
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("/content/drive/MyDrive/0D_3D_Composites/phase2_3_models"),
    )
    parser.add_argument("--master-csv", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    train_vqvae(
        dataset_root=args.dataset_root,
        models_dir=args.models_dir,
        master_csv=args.master_csv,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        num_workers=args.num_workers,
        use_amp=not args.no_amp,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
