"""Procedural generator for 512x512 mixed-dimensional (0D-3D) RVE microstructures.

Generates:
  1. 4-channel uint8 numpy arrays of shape (512, 512, 4) with mutually exclusive
     binary occupancy {0, 255} ordered as [0D_dots, 1D_tubes, 2D_sheets, 3D_flakes].
  2. 3-channel 8-bit RGB composite PNGs (512x512) matching the exact input contract
     of VQ_VAE_Microstructure.ipynb and HierarchicalDesignDIffusion_GetStressStrain.ipynb.
  3. Standardized metadata CSV containing `microstructure`, `phi_0d`..`phi_3d`,
     `seed`, and a `stresses` column ready for 32-point stress-strain curves.

All geometric and physical constants match phase1_mixed_dim/ASSUMPTIONS.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_dilation

# ---------------------------------------------------------------------------
# Constants mirrored from phase1_mixed_dim/ASSUMPTIONS.md
# ---------------------------------------------------------------------------
GRID_SIZE: int = 512
PIXEL_SIZE_NM: float = 0.5  # 0.5 nm/px -> 256 nm x 256 nm RVE
CHANNEL_NAMES: Tuple[str, str, str, str] = (
    "0D_dots",
    "1D_tubes",
    "2D_sheets",
    "3D_flakes",
)

# Bijective RGB prototypes on black (0, 0, 0) void background
RGB_COLORS: Dict[int, Tuple[int, int, int]] = {
    0: (255, 0, 0),    # 0D_dots   -> Red
    1: (0, 255, 0),    # 1D_tubes  -> Green
    2: (0, 0, 255),    # 2D_sheets -> Blue
    3: (255, 255, 0),  # 3D_flakes -> Yellow
}

# Dimensional geometry ranges (in pixels; multiply by PIXEL_SIZE_NM for nm)
DOT_RADIUS_RANGE: Tuple[int, int] = (3, 7)            # D = 3.0-7.0 nm
TUBE_LENGTH_RANGE: Tuple[int, int] = (60, 160)        # L = 30-80 nm
TUBE_WIDTH_RANGE: Tuple[int, int] = (3, 5)            # w = 1.5-2.5 nm
SHEET_LENGTH_RANGE: Tuple[int, int] = (100, 220)      # L = 50-110 nm
SHEET_THICKNESS_RANGE: Tuple[int, int] = (4, 7)       # t = 2.0-3.5 nm
SHEET_RIPPLE_AMP_RANGE: Tuple[float, float] = (1.5, 4.5)
FLAKE_DIAMETER_RANGE: Tuple[int, int] = (26, 60)      # D = 13-30 nm
FLAKE_VERTICES_RANGE: Tuple[int, int] = (6, 10)
FLAKE_ELONGATION_RANGE: Tuple[float, float] = (1.2, 2.4)

# Restacking and anti-restacking nucleation parameters
DEFAULT_P_RESTACK: float = 0.55
DEFAULT_P_ANTI_RESTACK: float = 0.65
SPACER_BAND_RADIUS_PX: int = 10  # 0.5-5.0 nm surface-adjacent spacer shell
STACK_OFFSET_UNSPACED_PX: Tuple[float, float] = (8.0, 12.0)
STACK_OFFSET_SPACED_PX: Tuple[float, float] = (12.0, 18.0)

# Precomputed 8-neighborhood offsets for 1-px periodic clearance checks
_NEIGHBOR_DR = np.array([-1, -1, -1, 0, 0, 0, 1, 1, 1], dtype=np.int32)
_NEIGHBOR_DC = np.array([-1, 0, 1, -1, 0, 1, -1, 0, 1], dtype=np.int32)

# Precomputed disk offsets for small integer radii (used for dots and brush stamping)
_DISK_CACHE: Dict[float, Tuple[np.ndarray, np.ndarray]] = {}


def _get_disk_offsets(radius: float) -> Tuple[np.ndarray, np.ndarray]:
    """Return integer (dr, dc) offsets within a Euclidean disk of given radius."""
    if radius not in _DISK_CACHE:
        r_ceil = int(np.ceil(radius))
        yy, xx = np.mgrid[-r_ceil : r_ceil + 1, -r_ceil : r_ceil + 1]
        mask = (xx * xx + yy * yy) <= (radius * radius + 1e-9)
        _DISK_CACHE[radius] = (yy[mask].astype(np.int32), xx[mask].astype(np.int32))
    return _DISK_CACHE[radius]


def _points_in_polygon(
    px: np.ndarray, py: np.ndarray, vx: np.ndarray, vy: np.ndarray
) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon test in pure NumPy."""
    inside = np.zeros(px.shape, dtype=bool)
    n = len(vx)
    j = n - 1
    for i in range(n):
        yi, yj = vy[i], vy[j]
        xi, xj = vx[i], vx[j]
        cond = (yi > py) != (yj > py)
        denom = (yj - yi) if (yj != yi) else 1e-12
        x_int = (xj - xi) * (py - yi) / denom + xi
        inside ^= cond & (px < x_int)
        j = i
    return inside


def _mark_with_clearance(
    clearance_mask: np.ndarray, rr: np.ndarray, cc: np.ndarray, grid_size: int
) -> None:
    """Mark pixels (rr, cc) and their 1-px periodic 8-neighborhood in clearance_mask."""
    nb_r = (rr[:, None] + _NEIGHBOR_DR[None, :]) % grid_size
    nb_c = (cc[:, None] + _NEIGHBOR_DC[None, :]) % grid_size
    clearance_mask[nb_r, nb_c] = True


def _periodic_spacer_band(
    sheet_mask: np.ndarray, occupied_mask: np.ndarray, radius_px: int
) -> np.ndarray:
    """Compute PBC-aware dilation shell around 2D sheets excluding occupied pixels."""
    pad = radius_px + 2
    padded = np.pad(sheet_mask, pad_width=pad, mode="wrap")
    yy, xx = np.mgrid[-radius_px : radius_px + 1, -radius_px : radius_px + 1]
    struct = (xx * xx + yy * yy) <= (radius_px * radius_px)
    dilated = binary_dilation(padded, structure=struct)
    band = dilated[pad:-pad, pad:-pad] & (~occupied_mask)
    return band


def _sample_3d_flake_pixels(
    rng: np.random.Generator, grid_size: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample periodic pixel coordinates for one irregular faceted 3D flake."""
    center_r = rng.uniform(0.0, grid_size)
    center_c = rng.uniform(0.0, grid_size)
    diameter = rng.uniform(FLAKE_DIAMETER_RANGE[0], FLAKE_DIAMETER_RANGE[1])
    base_r = 0.5 * diameter
    elong = rng.uniform(FLAKE_ELONGATION_RANGE[0], FLAKE_ELONGATION_RANGE[1])
    n_verts = int(rng.integers(FLAKE_VERTICES_RANGE[0], FLAKE_VERTICES_RANGE[1] + 1))
    theta = rng.uniform(0.0, 2.0 * np.pi)

    angles = np.linspace(0.0, 2.0 * np.pi, n_verts, endpoint=False)
    angles += rng.uniform(-0.25 * (2.0 * np.pi / n_verts), 0.25 * (2.0 * np.pi / n_verts), size=n_verts)
    radii = base_r * rng.uniform(0.70, 1.30, size=n_verts)

    # Elongate along local x and compress along local y to preserve area
    sx = np.sqrt(elong)
    sy = 1.0 / sx
    vx_local = radii * np.cos(angles) * sx
    vy_local = radii * np.sin(angles) * sy

    cos_t, sin_t = np.cos(theta), np.sin(theta)
    vx = vx_local * cos_t - vy_local * sin_t
    vy = vx_local * sin_t + vy_local * cos_t

    half_w = int(np.ceil(np.max(np.abs(vx)))) + 1
    half_h = int(np.ceil(np.max(np.abs(vy)))) + 1
    yy, xx = np.mgrid[-half_h : half_h + 1, -half_w : half_w + 1]
    inside = _points_in_polygon(xx.astype(np.float64), yy.astype(np.float64), vx, vy)

    rr = (np.rint(center_r).astype(np.int32) + yy[inside]) % grid_size
    cc = (np.rint(center_c).astype(np.int32) + xx[inside]) % grid_size
    return rr.astype(np.int32), cc.astype(np.int32)


def _sample_2d_sheet_pixels(
    rng: np.random.Generator,
    grid_size: int,
    anchor: Optional[Tuple[float, float, float, float]] = None,
    stack_offset_range: Tuple[float, float] = STACK_OFFSET_UNSPACED_PX,
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float, float]]:
    """Sample periodic pixel coordinates for a rippled 2D nanosheet cross-section."""
    length = rng.uniform(SHEET_LENGTH_RANGE[0], SHEET_LENGTH_RANGE[1])
    thickness = rng.uniform(SHEET_THICKNESS_RANGE[0], SHEET_THICKNESS_RANGE[1])
    amp = rng.uniform(SHEET_RIPPLE_AMP_RANGE[0], SHEET_RIPPLE_AMP_RANGE[1])
    n_half_waves = float(rng.integers(1, 3))
    phase = rng.uniform(0.0, 2.0 * np.pi)

    if anchor is not None:
        # Parallel restacking nucleation adjacent to an existing 2D sheet
        ar, ac, _, atheta = anchor
        theta = atheta + rng.normal(0.0, 0.06)
        side = -1.0 if rng.random() < 0.5 else 1.0
        d_stack = rng.uniform(stack_offset_range[0], stack_offset_range[1])
        tang_jitter = rng.uniform(-0.20 * length, 0.20 * length)
        # Normal vector to sheet angle theta (where tangent is (sin(theta), cos(theta)) in (r, c))
        center_r = (ar + side * d_stack * np.cos(theta) + tang_jitter * np.sin(theta)) % grid_size
        center_c = (ac - side * d_stack * np.sin(theta) + tang_jitter * np.cos(theta)) % grid_size
    else:
        center_r = rng.uniform(0.0, grid_size)
        center_c = rng.uniform(0.0, grid_size)
        theta = rng.uniform(0.0, np.pi)

    n_s = max(int(np.ceil(length * 1.5)), 20)
    s = np.linspace(-0.5 * length, 0.5 * length, n_s)
    ripple = amp * np.sin(n_half_waves * np.pi * (s / length + 0.5) + phase)

    half_t = 0.5 * thickness
    n_w = max(int(np.ceil(thickness * 2.0)), 5)
    offsets = np.linspace(-half_t, half_t, n_w)

    # Local coordinates (u along length, v along normal)
    uu = np.broadcast_to(s[:, None], (n_s, n_w))
    vv = ripple[:, None] + offsets[None, :]

    cos_t, sin_t = np.cos(theta), np.sin(theta)
    dc = uu * cos_t - vv * sin_t
    dr = uu * sin_t + vv * cos_t

    rr = np.rint(center_r + dr).astype(np.int32) % grid_size
    cc = np.rint(center_c + dc).astype(np.int32) % grid_size

    # Deduplicate rasterized pixels
    flat = np.unique(rr.ravel() * grid_size + cc.ravel())
    rr_u = (flat // grid_size).astype(np.int32)
    cc_u = (flat % grid_size).astype(np.int32)
    return rr_u, cc_u, (center_r, center_c, length, theta)


def _sample_1d_tube_pixels(
    rng: np.random.Generator,
    grid_size: int,
    seed_rc: Optional[Tuple[int, int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample periodic pixel coordinates for a curved 1D tube (quadratic Bezier)."""
    length = rng.uniform(TUBE_LENGTH_RANGE[0], TUBE_LENGTH_RANGE[1])
    width = rng.uniform(TUBE_WIDTH_RANGE[0], TUBE_WIDTH_RANGE[1])
    theta = rng.uniform(0.0, 2.0 * np.pi)
    bend = rng.uniform(-0.18 * length, 0.18 * length)

    if seed_rc is not None:
        mid_r, mid_c = float(seed_rc[0]), float(seed_rc[1])
    else:
        mid_r = rng.uniform(0.0, grid_size)
        mid_c = rng.uniform(0.0, grid_size)

    cos_t, sin_t = np.cos(theta), np.sin(theta)
    # Control points centered near (mid_r, mid_c)
    p0_c = mid_c - 0.5 * length * cos_t
    p0_r = mid_r - 0.5 * length * sin_t
    p2_c = mid_c + 0.5 * length * cos_t
    p2_r = mid_r + 0.5 * length * sin_t
    p1_c = mid_c - bend * sin_t
    p1_r = mid_r + bend * cos_t

    n_pts = max(int(np.ceil(length * 1.4)), 24)
    t = np.linspace(0.0, 1.0, n_pts)
    omt = 1.0 - t
    curve_c = (omt * omt) * p0_c + 2.0 * omt * t * p1_c + (t * t) * p2_c
    curve_r = (omt * omt) * p0_r + 2.0 * omt * t * p1_r + (t * t) * p2_r

    brush_radius = 0.5 * (width - 1.0)
    b_dr, b_dc = _get_disk_offsets(max(brush_radius, 1.0))

    rr = (np.rint(curve_r).astype(np.int32)[:, None] + b_dr[None, :]) % grid_size
    cc = (np.rint(curve_c).astype(np.int32)[:, None] + b_dc[None, :]) % grid_size

    flat = np.unique(rr.ravel() * grid_size + cc.ravel())
    return (flat // grid_size).astype(np.int32), (flat % grid_size).astype(np.int32)


def _sample_0d_dot_pixels(
    rng: np.random.Generator,
    grid_size: int,
    seed_rc: Optional[Tuple[int, int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample periodic pixel coordinates for an isotropic 0D circular dot."""
    radius = int(rng.integers(DOT_RADIUS_RANGE[0], DOT_RADIUS_RANGE[1] + 1))
    dr, dc = _get_disk_offsets(float(radius))
    if seed_rc is not None:
        r0, c0 = int(seed_rc[0]), int(seed_rc[1])
    else:
        r0 = int(rng.integers(0, grid_size))
        c0 = int(rng.integers(0, grid_size))
    rr = (r0 + dr) % grid_size
    cc = (c0 + dc) % grid_size
    return rr, cc


def rve_to_rgb(rve_4ch: np.ndarray) -> np.ndarray:
    """Convert a mutually exclusive (H, W, 4) uint8 RVE array into a bijective RGB image."""
    if rve_4ch.ndim != 3 or rve_4ch.shape[2] != 4:
        raise ValueError(f"Expected (H, W, 4) array, got shape {rve_4ch.shape}")
    h, w, _ = rve_4ch.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for ch, color in RGB_COLORS.items():
        mask = rve_4ch[:, :, ch] > 0
        rgb[mask] = color
    return rgb


def rgb_to_rve(rgb_img: np.ndarray) -> np.ndarray:
    """Invert a Phase 1 RGB composite image back into a (H, W, 4) uint8 RVE array."""
    if rgb_img.ndim != 3 or rgb_img.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got shape {rgb_img.shape}")
    h, w, _ = rgb_img.shape
    rve = np.zeros((h, w, 4), dtype=np.uint8)
    for ch, color in RGB_COLORS.items():
        match = (
            (rgb_img[:, :, 0] == color[0])
            & (rgb_img[:, :, 1] == color[1])
            & (rgb_img[:, :, 2] == color[2])
        )
        rve[match, ch] = 255
    return rve


def generate_rve(
    target_phi_0d: float = 0.0,
    target_phi_1d: float = 0.0,
    target_phi_2d: float = 0.0,
    target_phi_3d: float = 0.0,
    seed: int = 0,
    p_anti_restack: float = DEFAULT_P_ANTI_RESTACK,
    p_restack: float = DEFAULT_P_RESTACK,
    grid_size: int = GRID_SIZE,
    max_attempts_per_phase: int = 8000,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Procedurally generate a single 512x512x4 mixed-dimensional RVE and RGB composite.

    Placement order follows ASSUMPTIONS.md Section 3.1:
      1. 3D flakes (channel 3) with 1-px inter-flake clearance
      2. 2D sheets (channel 2) with 1-px clearance & restacking modulated by spacers
      3. 1D tubes (channel 1) with interfacial anti-restacking nucleation around 2D sheets
      4. 0D dots  (channel 0) with interfacial anti-restacking nucleation around 2D sheets
    """
    total_target = target_phi_0d + target_phi_1d + target_phi_2d + target_phi_3d
    if total_target > 0.85:
        raise ValueError(
            f"Total target volume fraction {total_target:.3f} exceeds packing limit 0.85."
        )
    if not (0.0 <= p_anti_restack <= 1.0):
        raise ValueError(f"p_anti_restack must be in [0, 1], got {p_anti_restack}")

    rng = np.random.default_rng(seed)
    n_pixels = grid_size * grid_size

    rve = np.zeros((grid_size, grid_size, 4), dtype=np.uint8)
    occupied = np.zeros((grid_size, grid_size), dtype=bool)
    clearance_rigid = np.zeros((grid_size, grid_size), dtype=bool)

    counts = {"0D_dots": 0, "1D_tubes": 0, "2D_sheets": 0, "3D_flakes": 0}

    # --- 1. Place 3D flakes (channel 3) ---
    target_px_3d = int(round(target_phi_3d * n_pixels))
    placed_px_3d = 0
    attempts = 0
    while placed_px_3d < target_px_3d and attempts < max_attempts_per_phase:
        attempts += 1
        rr, cc = _sample_3d_flake_pixels(rng, grid_size)
        if rr.size == 0 or np.any(clearance_rigid[rr, cc]):
            continue
        rve[rr, cc, 3] = 255
        occupied[rr, cc] = True
        _mark_with_clearance(clearance_rigid, rr, cc, grid_size)
        placed_px_3d += rr.size
        counts["3D_flakes"] += 1

    # --- 2. Place 2D sheets (channel 2) ---
    has_spacers = (target_phi_0d + target_phi_1d) > 0.0
    p_restack_eff = (
        p_restack * (1.0 - p_anti_restack) if has_spacers else p_restack
    )
    stack_offset_range = (
        STACK_OFFSET_SPACED_PX if has_spacers else STACK_OFFSET_UNSPACED_PX
    )

    sheet_anchors: List[Tuple[float, float, float, float]] = []
    target_px_2d = int(round(target_phi_2d * n_pixels))
    placed_px_2d = 0
    attempts = 0
    while placed_px_2d < target_px_2d and attempts < max_attempts_per_phase:
        attempts += 1
        anchor = None
        if sheet_anchors and rng.random() < p_restack_eff:
            anchor = sheet_anchors[int(rng.integers(0, len(sheet_anchors)))]
        rr, cc, meta = _sample_2d_sheet_pixels(
            rng, grid_size, anchor=anchor, stack_offset_range=stack_offset_range
        )
        if rr.size == 0 or np.any(clearance_rigid[rr, cc]):
            continue
        rve[rr, cc, 2] = 255
        occupied[rr, cc] = True
        _mark_with_clearance(clearance_rigid, rr, cc, grid_size)
        placed_px_2d += rr.size
        sheet_anchors.append(meta)
        counts["2D_sheets"] += 1

    # Compute PBC-aware interfacial spacer zone around 2D sheets (if any)
    spacer_band_coords: Optional[np.ndarray] = None
    if placed_px_2d > 0 and has_spacers:
        sheet_mask = rve[:, :, 2] > 0
        band = _periodic_spacer_band(sheet_mask, occupied, SPACER_BAND_RADIUS_PX)
        spacer_band_coords = np.argwhere(band)

    def _draw_spacer_seed() -> Optional[Tuple[int, int]]:
        if (
            spacer_band_coords is not None
            and len(spacer_band_coords) > 0
            and rng.random() < p_anti_restack
        ):
            idx = int(rng.integers(0, len(spacer_band_coords)))
            rc = spacer_band_coords[idx]
            return int(rc[0]), int(rc[1])
        return None

    # --- 3. Place 1D tubes (channel 1) ---
    clearance_1d = occupied.copy()
    target_px_1d = int(round(target_phi_1d * n_pixels))
    placed_px_1d = 0
    attempts = 0
    while placed_px_1d < target_px_1d and attempts < max_attempts_per_phase:
        attempts += 1
        seed_rc = _draw_spacer_seed()
        rr, cc = _sample_1d_tube_pixels(rng, grid_size, seed_rc=seed_rc)
        if rr.size == 0 or np.any(clearance_1d[rr, cc]):
            continue
        rve[rr, cc, 1] = 255
        occupied[rr, cc] = True
        _mark_with_clearance(clearance_1d, rr, cc, grid_size)
        placed_px_1d += rr.size
        counts["1D_tubes"] += 1

    # --- 4. Place 0D dots (channel 0) ---
    clearance_0d = occupied.copy()
    target_px_0d = int(round(target_phi_0d * n_pixels))
    placed_px_0d = 0
    attempts = 0
    while placed_px_0d < target_px_0d and attempts < max_attempts_per_phase:
        attempts += 1
        seed_rc = _draw_spacer_seed()
        rr, cc = _sample_0d_dot_pixels(rng, grid_size, seed_rc=seed_rc)
        if rr.size == 0 or np.any(clearance_0d[rr, cc]):
            continue
        rve[rr, cc, 0] = 255
        occupied[rr, cc] = True
        _mark_with_clearance(clearance_0d, rr, cc, grid_size)
        placed_px_0d += rr.size
        counts["0D_dots"] += 1

    rgb = rve_to_rgb(rve)

    phi_0d = float(np.count_nonzero(rve[:, :, 0])) / n_pixels
    phi_1d = float(np.count_nonzero(rve[:, :, 1])) / n_pixels
    phi_2d = float(np.count_nonzero(rve[:, :, 2])) / n_pixels
    phi_3d = float(np.count_nonzero(rve[:, :, 3])) / n_pixels

    info: Dict[str, Any] = {
        "phi_0d": round(phi_0d, 6),
        "phi_1d": round(phi_1d, 6),
        "phi_2d": round(phi_2d, 6),
        "phi_3d": round(phi_3d, 6),
        "phi_total": round(phi_0d + phi_1d + phi_2d + phi_3d, 6),
        "target_phi_0d": round(float(target_phi_0d), 6),
        "target_phi_1d": round(float(target_phi_1d), 6),
        "target_phi_2d": round(float(target_phi_2d), 6),
        "target_phi_3d": round(float(target_phi_3d), 6),
        "p_anti_restack": float(p_anti_restack),
        "p_restack_eff": round(float(p_restack_eff), 6),
        "seed": int(seed),
        "object_counts": counts,
    }
    return rve, rgb, info


def save_rve_sample(
    rve_4ch: np.ndarray,
    rgb_img: np.ndarray,
    info: Dict[str, Any],
    out_dir: Path,
    sample_id: int,
    label: str = "custom",
    stresses: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Save a generated RVE (.npy + RGB .png) and return its metadata CSV record."""
    out_dir = Path(out_dir)
    img_dir = out_dir / "images"
    arr_dir = out_dir / "arrays"
    img_dir.mkdir(parents=True, exist_ok=True)
    arr_dir.mkdir(parents=True, exist_ok=True)

    stem = f"rve_{sample_id:04d}_{label}"
    png_rel = Path("images") / f"{stem}.png"
    npy_rel = Path("arrays") / f"{stem}.npy"

    Image.fromarray(rgb_img, mode="RGB").save(out_dir / png_rel, format="PNG")
    np.save(out_dir / npy_rel, rve_4ch)

    stress_str = ""
    if stresses is not None:
        stress_str = "[" + ", ".join(f"{float(v):.8e}" for v in stresses) + "]"

    record: Dict[str, Any] = {
        "sample_id": int(sample_id),
        "label": label,
        "microstructure": png_rel.as_posix(),
        "rve_array": npy_rel.as_posix(),
        "phi_0d": info["phi_0d"],
        "phi_1d": info["phi_1d"],
        "phi_2d": info["phi_2d"],
        "phi_3d": info["phi_3d"],
        "phi_total": info["phi_total"],
        "target_phi_0d": info["target_phi_0d"],
        "target_phi_1d": info["target_phi_1d"],
        "target_phi_2d": info["target_phi_2d"],
        "target_phi_3d": info["target_phi_3d"],
        "p_anti_restack": info["p_anti_restack"],
        "seed": info["seed"],
        "stresses": stress_str,
    }
    return record


def write_metadata_csv(records: List[Dict[str, Any]], csv_path: Path) -> pd.DataFrame:
    """Write standardized metadata CSV matching the HierarchicalDesign notebook contract."""
    columns = [
        "sample_id",
        "label",
        "microstructure",
        "rve_array",
        "phi_0d",
        "phi_1d",
        "phi_2d",
        "phi_3d",
        "phi_total",
        "target_phi_0d",
        "target_phi_1d",
        "target_phi_2d",
        "target_phi_3d",
        "p_anti_restack",
        "seed",
        "stresses",
    ]
    df = pd.DataFrame(records, columns=columns)
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    return df


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 512x512 4-channel (0D-3D) RVE microstructures and RGB PNGs."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("phase1_mixed_dim/data/generated"),
        help="Output directory for images/, arrays/, and metadata.csv.",
    )
    parser.add_argument("--phi-0d", type=float, default=0.05)
    parser.add_argument("--phi-1d", type=float, default=0.08)
    parser.add_argument("--phi-2d", type=float, default=0.10)
    parser.add_argument("--phi-3d", type=float, default=0.12)
    parser.add_argument("--p-anti-restack", type=float, default=DEFAULT_P_ANTI_RESTACK)
    parser.add_argument("--n-samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--label", type=str, default="mixed_0d3d")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    records: List[Dict[str, Any]] = []
    for i in range(args.n_samples):
        rve, rgb, info = generate_rve(
            target_phi_0d=args.phi_0d,
            target_phi_1d=args.phi_1d,
            target_phi_2d=args.phi_2d,
            target_phi_3d=args.phi_3d,
            seed=args.seed + i,
            p_anti_restack=args.p_anti_restack,
        )
        rec = save_rve_sample(
            rve_4ch=rve,
            rgb_img=rgb,
            info=info,
            out_dir=args.out_dir,
            sample_id=i,
            label=args.label,
        )
        records.append(rec)
    csv_path = args.out_dir / "metadata.csv"
    df = write_metadata_csv(records, csv_path)
    print(f"Generated {len(df)} RVE sample(s) in {args.out_dir}")
    print(df[["sample_id", "microstructure", "phi_0d", "phi_1d", "phi_2d", "phi_3d", "seed"]])


if __name__ == "__main__":
    main()
