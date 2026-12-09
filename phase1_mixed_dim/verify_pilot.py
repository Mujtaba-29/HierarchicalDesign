"""Pilot verification suite for Phase 1 mixed-dimensional (0D-3D) RVE & LAMMPS pipeline.

Generates 8 diverse pilot RVEs:
  - 4 pure-dimensional regimes : pure 0D, pure 1D, pure 2D, pure 3D
  - 4 mixed-dimensional hybrids: 0D+2D, 1D+2D, 0D+1D+2D, 0D+1D+2D+3D

Outputs:
  - phase1_mixed_dim/data/pilot/images/*.png         (512x512 RGB composites)
  - phase1_mixed_dim/data/pilot/arrays/*.npy         (512x512x4 uint8 arrays)
  - phase1_mixed_dim/data/pilot/metadata.csv         (notebook-compatible CSV)
  - phase1_mixed_dim/data/pilot/lammps_sample_0/     (data.rve + in.compress for sample 0)
  - phase1_mixed_dim/pilot_grid.png                  (2x4 contact-sheet figure)
  - phase1_mixed_dim/provenance_manifest.json        (software versions, params, checks)
"""

from __future__ import annotations

import datetime
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import PIL
from PIL import Image
import scipy

# Ensure sibling modules import cleanly whether run from repo root or phase1_mixed_dim/
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import generate_0d3d_rve as rve_gen
import rve_to_lammps as rve_lmp

# 8 diverse pilot specifications (4 pure + 4 mixed-dimensional hybrids)
PILOT_SPECS: List[Dict[str, Any]] = [
    {
        "sample_id": 0,
        "label": "pure_0d",
        "title": "0: Pure 0D Dots",
        "phi": (0.20, 0.00, 0.00, 0.00),
        "seed": 1000,
    },
    {
        "sample_id": 1,
        "label": "pure_1d",
        "title": "1: Pure 1D Tubes",
        "phi": (0.00, 0.22, 0.00, 0.00),
        "seed": 1001,
    },
    {
        "sample_id": 2,
        "label": "pure_2d",
        "title": "2: Pure 2D Sheets (Restacked)",
        "phi": (0.00, 0.00, 0.25, 0.00),
        "seed": 1002,
    },
    {
        "sample_id": 3,
        "label": "pure_3d",
        "title": "3: Pure 3D Flakes",
        "phi": (0.00, 0.00, 0.00, 0.30),
        "seed": 1003,
    },
    {
        "sample_id": 4,
        "label": "hybrid_0d_2d",
        "title": "4: Hybrid 0D + 2D",
        "phi": (0.08, 0.00, 0.20, 0.00),
        "seed": 1004,
    },
    {
        "sample_id": 5,
        "label": "hybrid_1d_2d",
        "title": "5: Hybrid 1D + 2D",
        "phi": (0.00, 0.12, 0.18, 0.00),
        "seed": 1005,
    },
    {
        "sample_id": 6,
        "label": "hybrid_0d_1d_2d",
        "title": "6: Hybrid 0D + 1D + 2D",
        "phi": (0.06, 0.10, 0.14, 0.00),
        "seed": 1006,
    },
    {
        "sample_id": 7,
        "label": "hybrid_0d_1d_2d_3d",
        "title": "7: Hybrid 0D + 1D + 2D + 3D",
        "phi": (0.05, 0.08, 0.10, 0.12),
        "seed": 1007,
    },
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _get_git_commit(repo_dir: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_dir),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except Exception:
        return "unknown"


def _render_contact_sheet(
    rgb_list: List[np.ndarray],
    specs: List[Dict[str, Any]],
    infos: List[Dict[str, Any]],
    out_path: Path,
) -> None:
    """Save a 2x4 contact-sheet image summarizing all 8 pilot RVEs."""
    fig, axes = plt.subplots(
        2,
        4,
        figsize=(16.8, 9.2),
        dpi=200,
        gridspec_kw={"wspace": 0.14, "hspace": 0.24},
    )
    fig.patch.set_facecolor("#111418")

    for ax, rgb, spec, info in zip(axes.flat, rgb_list, specs, infos):
        ax.imshow(rgb, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#444c56")
            spine.set_linewidth(1.0)

        subtitle = (
            f"φ=[{info['phi_0d']:.2f}, {info['phi_1d']:.2f}, "
            f"{info['phi_2d']:.2f}, {info['phi_3d']:.2f}]  "
            f"tot={info['phi_total']:.2f} | s={spec['seed']}"
        )
        ax.set_title(
            f"{spec['title']}\n{subtitle}",
            color="#f0f6fc",
            fontsize=8.2,
            pad=7,
            fontweight="bold",
        )

        # 50 nm (100 px) scale bar in lower-right corner
        bar_px = int(round(50.0 / rve_gen.PIXEL_SIZE_NM))
        ax.plot(
            [512 - 20 - bar_px, 512 - 20],
            [512 - 22, 512 - 22],
            color="white",
            linewidth=2.5,
        )
        ax.text(
            512 - 20 - bar_px / 2.0,
            512 - 34,
            "50 nm",
            color="white",
            fontsize=7.5,
            ha="center",
            va="bottom",
            bbox={"facecolor": "black", "alpha": 0.55, "pad": 1.2, "edgecolor": "none"},
        )

    legend_handles = [
        mpatches.Patch(color=(1.0, 0.0, 0.0), label="Ch 0: 0D Dots (Red)"),
        mpatches.Patch(color=(0.0, 1.0, 0.0), label="Ch 1: 1D Tubes (Green)"),
        mpatches.Patch(color=(0.0, 0.0, 1.0), label="Ch 2: 2D Sheets (Blue)"),
        mpatches.Patch(color=(1.0, 1.0, 0.0), label="Ch 3: 3D Flakes (Yellow)"),
        mpatches.Patch(facecolor=(0.0, 0.0, 0.0), edgecolor="#666666", label="Void / Pore (Black)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=9.5,
        labelcolor="#f0f6fc",
        bbox_to_anchor=(0.5, 0.015),
    )
    fig.suptitle(
        "Phase 1 Mixed-Dimensional (0D-3D) Pilot RVEs  |  512x512 px (256x256 nm, 0.5 nm/px, p_anti_restack=0.65)",
        color="#ffffff",
        fontsize=12.5,
        fontweight="bold",
        y=0.975,
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.89, bottom=0.075, wspace=0.14, hspace=0.24)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def run_pilot_verification() -> Dict[str, Any]:
    """Run full Phase 1 pilot generation, LAMMPS export, and contract verification."""
    pilot_data_dir = SCRIPT_DIR / "data" / "pilot"
    contact_sheet_path = SCRIPT_DIR / "pilot_grid.png"
    manifest_path = SCRIPT_DIR / "provenance_manifest.json"
    lammps_sample0_dir = pilot_data_dir / "lammps_sample_0"

    records: List[Dict[str, Any]] = []
    infos: List[Dict[str, Any]] = []
    rgb_list: List[np.ndarray] = []
    rve_sample0: np.ndarray | None = None

    checks: Dict[str, Any] = {
        "rve_shape_dtype_ok": True,
        "channel_mutual_exclusivity_ok": True,
        "rgb_roundtrip_bijection_ok": True,
        "notebook_pil_rgb_load_ok": True,
        "csv_contract_ok": False,
        "lammps_sample0_files_ok": False,
    }

    for spec in PILOT_SPECS:
        t0, t1, t2, t3 = spec["phi"]
        rve, rgb, info = rve_gen.generate_rve(
            target_phi_0d=t0,
            target_phi_1d=t1,
            target_phi_2d=t2,
            target_phi_3d=t3,
            seed=spec["seed"],
            p_anti_restack=rve_gen.DEFAULT_P_ANTI_RESTACK,
        )

        # Contract checks per sample
        if rve.shape != (512, 512, 4) or rve.dtype != np.uint8:
            checks["rve_shape_dtype_ok"] = False
        if np.any((rve > 0).sum(axis=-1) > 1):
            checks["channel_mutual_exclusivity_ok"] = False
        if not np.array_equal(rve_gen.rgb_to_rve(rgb), rve):
            checks["rgb_roundtrip_bijection_ok"] = False

        rec = rve_gen.save_rve_sample(
            rve_4ch=rve,
            rgb_img=rgb,
            info=info,
            out_dir=pilot_data_dir,
            sample_id=spec["sample_id"],
            label=spec["label"],
        )

        # Verify exact notebook Image.open(...).convert('RGB') readback
        reloaded = Image.open(pilot_data_dir / rec["microstructure"]).convert("RGB")
        if reloaded.size != (512, 512) or not np.array_equal(np.asarray(reloaded), rgb):
            checks["notebook_pil_rgb_load_ok"] = False

        records.append(rec)
        infos.append(info)
        rgb_list.append(rgb)
        if spec["sample_id"] == 0:
            rve_sample0 = rve

    # Write standardized metadata CSV and validate required notebook columns
    csv_path = pilot_data_dir / "metadata.csv"
    df = rve_gen.write_metadata_csv(records, csv_path)
    required_cols = {
        "microstructure",
        "phi_0d",
        "phi_1d",
        "phi_2d",
        "phi_3d",
        "seed",
        "stresses",
    }
    checks["csv_contract_ok"] = required_cols.issubset(set(df.columns)) and len(df) == 8

    # Save 2x4 contact sheet
    _render_contact_sheet(rgb_list, PILOT_SPECS, infos, contact_sheet_path)

    # Generate LAMMPS data.rve and in.compress for sample 0 (default stride=4)
    assert rve_sample0 is not None
    lmp_summary = rve_lmp.rve_to_lammps(
        rve_4ch=rve_sample0,
        out_dir=lammps_sample0_dir,
        stride=rve_lmp.DEFAULT_STRIDE,
        vel_seed=rve_lmp.DEFAULT_VEL_SEED,
        run_lammps=False,
    )

    data_rve_path = Path(lmp_summary["data_file"])
    in_compress_path = Path(lmp_summary["input_script"])
    in_text = in_compress_path.read_text(encoding="utf-8")
    box_s0 = lmp_summary["box_angstrom"]
    checks["lammps_sample0_files_ok"] = (
        data_rve_path.exists()
        and in_compress_path.exists()
        and lmp_summary["n_atoms"] > 0
        and lmp_summary["n_bonds"] > 0
        and abs((box_s0["zhi"] - box_s0["zlo"]) - 5.0) < 1e-6
        and len(lmp_summary["strain_points"]) == 32
        and abs(lmp_summary["strain_points"][-1] - 0.60) < 1e-6
        and "pair_style      lj/cut" in in_text
        and "bond_style      harmonic" in in_text
        and "variable        sig_corr equal v_sig_raw-${s0}" in in_text
    )

    lammps_bin = rve_lmp.detect_lammps_executable()

    manifest: Dict[str, Any] = {
        "schema_version": "1.0.0",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_commit": _get_git_commit(SCRIPT_DIR.parent),
        "environment": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "packages": {
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "pandas": pd.__version__,
                "matplotlib": matplotlib.__version__,
                "pillow": PIL.__version__,
            },
            "lammps_executable": lammps_bin,
        },
        "parameters": {
            "grid_size_px": rve_gen.GRID_SIZE,
            "pixel_size_nm": rve_gen.PIXEL_SIZE_NM,
            "rve_physical_size_nm": rve_gen.GRID_SIZE * rve_gen.PIXEL_SIZE_NM,
            "channel_names": list(rve_gen.CHANNEL_NAMES),
            "rgb_color_map": {str(k): list(v) for k, v in rve_gen.RGB_COLORS.items()},
            "p_restack_baseline": rve_gen.DEFAULT_P_RESTACK,
            "p_anti_restack": rve_gen.DEFAULT_P_ANTI_RESTACK,
            "spacer_band_radius_px": rve_gen.SPACER_BAND_RADIUS_PX,
            "lammps_units": "metal",
            "lammps_atom_style": "bond",
            "lammps_default_stride": rve_lmp.DEFAULT_STRIDE,
            "lammps_slab_thickness_A": rve_lmp.PIXEL_SIZE_ANGSTROM,
            "lammps_num_strain_points": rve_lmp.NUM_STRAIN_POINTS,
            "lammps_max_compressive_strain": rve_lmp.MAX_COMPRESSIVE_STRAIN,
            "lammps_anneal_start_K": rve_lmp.ANNEAL_START_K,
            "lammps_temperature_K": rve_lmp.TEMPERATURE_K,
            "lammps_base_timestep_ps": rve_lmp.TIMESTEP_PS,
            "lammps_default_timestep_ps": rve_lmp.TIMESTEP_PS * rve_lmp.DEFAULT_STRIDE,
            "lammps_vel_seed": rve_lmp.DEFAULT_VEL_SEED,
            "lammps_lj_base_cutoff_A": rve_lmp.LJ_CUTOFF_A,
            "lammps_bond_k_orth_eV_A2": {str(k): v for k, v in rve_lmp.BOND_K_ORTH.items()},
            "lammps_atom_masses_g_mol": {
                str(k): {"mass": v[0], "phase": v[1]} for k, v in rve_lmp.ATOM_MASSES.items()
            },
            "lammps_lj_pair_params": {
                f"{i}-{j}": {"epsilon_eV": eps, "sigma_A": round(sig, 6)}
                for (i, j), (eps, sig) in sorted(rve_lmp.LJ_PAIR_PARAMS.items())
            },
        },
        "pilot_samples": [
            {
                **rec,
                "object_counts": info["object_counts"],
                "p_restack_eff": info["p_restack_eff"],
            }
            for rec, info in zip(records, infos)
        ],
        "lammps_sample_0": {
            **lmp_summary,
            "data_rve_sha256": _sha256_file(data_rve_path),
            "in_compress_sha256": _sha256_file(in_compress_path),
        },
        "artifacts": {
            "contact_sheet": str(contact_sheet_path.relative_to(SCRIPT_DIR.parent)),
            "contact_sheet_sha256": _sha256_file(contact_sheet_path),
            "metadata_csv": str(csv_path.relative_to(SCRIPT_DIR.parent)),
            "metadata_csv_sha256": _sha256_file(csv_path),
        },
        "verification_checks": checks,
        "all_checks_passed": all(checks.values()),
    }

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print("=== Phase 1 Pilot Verification Complete ===")
    print(f"Contact sheet : {contact_sheet_path}")
    print(f"Metadata CSV  : {csv_path}")
    print(f"LAMMPS sample0: {lammps_sample0_dir} ({lmp_summary['n_atoms']} atoms, {lmp_summary['n_bonds']} bonds)")
    print(f"Manifest      : {manifest_path}")
    print("\nRealized Volume Fractions:")
    print(
        df[["sample_id", "label", "phi_0d", "phi_1d", "phi_2d", "phi_3d", "phi_total", "seed"]].to_string(
            index=False
        )
    )
    print("\nVerification Checks:")
    for k, v in checks.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")

    if not manifest["all_checks_passed"]:
        raise RuntimeError("One or more Phase 1 verification checks failed!")
    return manifest


if __name__ == "__main__":
    run_pilot_verification()
