"""Convert a 512x512x4 mixed-dimensional RVE array into 2D coarse-grained LAMMPS files.

Generates:
  - data.rve    : 2D coarse-grained LAMMPS data file (atom_style bond, units metal)
  - in.compress : LAMMPS uniaxial y-compression script implementing the 32-step
                  compressive strain protocol up to engineering strain 0.60

Also provides utilities to execute LAMMPS (if installed), parse stress_strain.dat
into a 32-point stress-strain list, and format stresses for the metadata CSV contract
expected by HierarchicalDesignDIffusion_GetStressStrain.ipynb.

All physical constants match phase1_mixed_dim/ASSUMPTIONS.md.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Physical & simulation constants mirrored from phase1_mixed_dim/ASSUMPTIONS.md
# ---------------------------------------------------------------------------
PIXEL_SIZE_NM: float = 0.5
PIXEL_SIZE_ANGSTROM: float = PIXEL_SIZE_NM * 10.0  # 5.0 Angstrom/px

# Coarse-grained bead masses (g/mol) for 0.125 nm^3 voxel (stride=1)
ATOM_MASSES: Dict[int, Tuple[float, str]] = {
    1: (240.0, "0D_dots"),
    2: (120.0, "1D_tubes"),
    3: (160.0, "2D_sheets"),
    4: (320.0, "3D_flakes"),
}

# Intra-filler harmonic bond stiffness K (eV / Angstrom^2) for orthogonal neighbors
# Diagonal (8-connected) bonds use K / 2 at r0 = sqrt(2) * a0 for 2D shear rigidity
BOND_K_ORTH: Dict[int, float] = {
    1: 3.50,  # 0D_dots
    2: 6.00,  # 1D_tubes
    3: 5.00,  # 2D_sheets
    4: 4.00,  # 3D_flakes
}

# Non-bonded & inter-dimensional Lennard-Jones 12-6 parameters: (epsilon_eV, sigma_A)
# Base sigma_0 = a0 / 2^(1/6) = 4.454494 A places r_min at a0 = 5.0 A
SIGMA_BASE_A: float = PIXEL_SIZE_ANGSTROM / (2.0 ** (1.0 / 6.0))
LJ_CUTOFF_A: float = 12.5

LJ_PAIR_PARAMS: Dict[Tuple[int, int], Tuple[float, float]] = {
    (1, 1): (0.040, SIGMA_BASE_A),
    (2, 2): (0.065, SIGMA_BASE_A),
    (3, 3): (0.110, SIGMA_BASE_A),
    (4, 4): (0.055, SIGMA_BASE_A),
    (1, 2): (0.055, SIGMA_BASE_A),
    (1, 3): (0.085, 4.6000),
    (1, 4): (0.050, SIGMA_BASE_A),
    (2, 3): (0.095, 4.6000),
    (2, 4): (0.060, SIGMA_BASE_A),
    (3, 4): (0.075, 4.5000),
}

# 32-step compressive strain protocol (k = 0..31 spanning 0.00 -> 0.60)
NUM_STRAIN_POINTS: int = 32
NUM_COMPRESS_INCREMENTS: int = NUM_STRAIN_POINTS - 1  # 31 increments
MAX_COMPRESSIVE_STRAIN: float = 0.60
STRAIN_GRID: np.ndarray = np.linspace(0.0, MAX_COMPRESSIVE_STRAIN, NUM_STRAIN_POINTS)

# Default spatial coarsening stride: 4 -> 2.0 nm/bead (fixed Lz = 5.0 A preserves modulus/density)
DEFAULT_STRIDE: int = 4

# MD integration & quasi-static damped minimization protocol parameters (Buehler 2023, Sec. 4.4)
ANNEAL_START_K: float = 50.0
TEMPERATURE_K: float = 10.0       # Low-T Langevin damping during incremental deformation
TIMESTEP_PS: float = 0.005        # Base timestep at stride=1 (scaled linearly with stride ~ sqrt(m))
TDAMP_PS: float = 0.5             # Base Langevin damping time at stride=1 (scaled with stride)
EQUIL_STEPS: int = 150            # Brief damped thermal anneal between initial CG minimizations
DEFORM_STEPS_PER_INC: int = 100   # Damped dynamic ramp steps per strain increment
MIN_MAXITER_INIT: int = 800
MIN_MAXEVAL_INIT: int = 3000
MIN_MAXITER_STEP: int = 150
MIN_MAXEVAL_STEP: int = 600
DEFAULT_VEL_SEED: int = 4928459


def _downsample_rve(rve_4ch: np.ndarray, stride: int) -> np.ndarray:
    """Coarsen a (H, W, 4) RVE by integer stride using 25%-occupancy dominant-phase pooling.

    A 25% block-occupancy threshold (4/16 px at stride=4) preserves thin 3-px 1D tubes
    and 4-px 2D sheets as connected networks while preventing 1-px edge dilation bloat.
    """
    if stride == 1:
        return rve_4ch
    h, w, c = rve_4ch.shape
    if h % stride != 0 or w % stride != 0:
        raise ValueError(f"RVE shape {(h, w)} is not divisible by stride={stride}")
    h_new, w_new = h // stride, w // stride
    blocks = (rve_4ch > 0).reshape(h_new, stride, w_new, stride, c)
    counts = blocks.sum(axis=(1, 3))  # (h_new, w_new, 4)
    total = counts.sum(axis=-1)
    dominant = np.argmax(counts, axis=-1)
    thresh = max(1, (stride * stride) // 4)
    occ = total >= thresh
    out = np.zeros((h_new, w_new, c), dtype=np.uint8)
    rr, cc = np.nonzero(occ)
    out[rr, cc, dominant[rr, cc]] = 255
    return out


def _periodic_component_ids(type_grid: np.ndarray) -> np.ndarray:
    """Assign periodic 8-connected molecule IDs per atom type using union-find."""
    h, w = type_grid.shape
    mol_grid = np.zeros((h, w), dtype=np.int32)
    occupied_rc = np.argwhere(type_grid > 0)
    if len(occupied_rc) == 0:
        return mol_grid

    # Map occupied pixel flat index -> dense index 0..N-1
    flat_to_idx = np.full(h * w, -1, dtype=np.int32)
    occ_flat = occupied_rc[:, 0] * w + occupied_rc[:, 1]
    n_occ = len(occ_flat)
    flat_to_idx[occ_flat] = np.arange(n_occ, dtype=np.int32)

    parent = np.arange(n_occ, dtype=np.int32)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    shifts = ((0, 1), (1, 0), (1, 1), (1, -1))
    for dr, dc in shifts:
        nb_type = np.roll(np.roll(type_grid, -dr, axis=0), -dc, axis=1)
        same = (type_grid > 0) & (type_grid == nb_type)
        rr, cc = np.nonzero(same)
        if rr.size == 0:
            continue
        nr = (rr + dr) % h
        nc = (cc + dc) % w
        idx_a = flat_to_idx[rr * w + cc]
        idx_b = flat_to_idx[nr * w + nc]
        for a, b in zip(idx_a.tolist(), idx_b.tolist()):
            union(a, b)

    roots = np.array([find(i) for i in range(n_occ)], dtype=np.int32)
    _, remapped = np.unique(roots, return_inverse=True)
    mol_grid[occupied_rc[:, 0], occupied_rc[:, 1]] = remapped + 1
    return mol_grid


def extract_atoms_and_bonds(
    rve_4ch: np.ndarray, stride: int = DEFAULT_STRIDE
) -> Dict[str, Any]:
    """Convert a (512, 512, 4) uint8 RVE array into 2D coarse-grained atoms and bonds."""
    if rve_4ch.ndim != 3 or rve_4ch.shape[2] != 4:
        raise ValueError(f"Expected RVE shape (H, W, 4), got {rve_4ch.shape}")

    # Verify mutual exclusivity before conversion
    occ_channels = (rve_4ch > 0).sum(axis=-1)
    if np.any(occ_channels > 1):
        raise ValueError(
            "RVE channels are not mutually exclusive; overlapping pixels would create "
            "superimposed LAMMPS atoms."
        )

    rve_eff = _downsample_rve(rve_4ch, stride=stride)
    h, w, _ = rve_eff.shape
    a0 = PIXEL_SIZE_ANGSTROM * float(stride)

    # Atom type grid: 0 = void, 1..4 = [0D, 1D, 2D, 3D]
    type_grid = np.zeros((h, w), dtype=np.int32)
    for ch in range(4):
        type_grid[rve_eff[:, :, ch] > 0] = ch + 1

    occ_rr, occ_cc = np.nonzero(type_grid > 0)
    n_atoms = int(occ_rr.size)
    if n_atoms == 0:
        raise ValueError("RVE contains zero occupied pixels; cannot build LAMMPS data file.")

    atom_id_grid = np.zeros((h, w), dtype=np.int32)
    atom_ids = np.arange(1, n_atoms + 1, dtype=np.int32)
    atom_id_grid[occ_rr, occ_cc] = atom_ids

    mol_grid = _periodic_component_ids(type_grid)
    mol_ids = mol_grid[occ_rr, occ_cc]
    atom_types = type_grid[occ_rr, occ_cc]

    # Pixel (r, c) -> Cartesian (x, y, z) in Angstroms (invert r so image top is +y)
    xs = (occ_cc.astype(np.float64) + 0.5) * a0
    ys = ((h - 1 - occ_rr).astype(np.float64) + 0.5) * a0
    zs = np.zeros(n_atoms, dtype=np.float64)

    # Build periodic 8-connected intra-filler harmonic bonds using forward half-neighborhood
    bond_types_list: List[np.ndarray] = []
    bond_a1_list: List[np.ndarray] = []
    bond_a2_list: List[np.ndarray] = []

    forward_shifts = (
        (0, 1, 0),   # orthogonal right  -> bond types 1..4
        (1, 0, 0),   # orthogonal down   -> bond types 1..4
        (1, 1, 4),   # diagonal down-rt  -> bond types 5..8
        (1, -1, 4),  # diagonal down-lt  -> bond types 5..8
    )
    for dr, dc, btype_offset in forward_shifts:
        nb_type = np.roll(np.roll(type_grid, -dr, axis=0), -dc, axis=1)
        nb_id = np.roll(np.roll(atom_id_grid, -dr, axis=0), -dc, axis=1)
        same = (type_grid > 0) & (type_grid == nb_type)
        if not np.any(same):
            continue
        bond_types_list.append((type_grid[same] + btype_offset).astype(np.int32))
        bond_a1_list.append(atom_id_grid[same].astype(np.int32))
        bond_a2_list.append(nb_id[same].astype(np.int32))

    if bond_types_list:
        bond_types = np.concatenate(bond_types_list)
        bond_a1 = np.concatenate(bond_a1_list)
        bond_a2 = np.concatenate(bond_a2_list)
    else:
        bond_types = np.empty(0, dtype=np.int32)
        bond_a1 = np.empty(0, dtype=np.int32)
        bond_a2 = np.empty(0, dtype=np.int32)

    lx = float(w) * a0
    ly = float(h) * a0
    lz = PIXEL_SIZE_ANGSTROM  # Fixed 0.5 nm slab thickness preserves density & modulus across strides

    return {
        "n_atoms": n_atoms,
        "n_bonds": int(bond_types.size),
        "n_molecules": int(mol_ids.max()),
        "stride": int(stride),
        "a0_angstrom": a0,
        "box_angstrom": {"xlo": 0.0, "xhi": lx, "ylo": 0.0, "yhi": ly, "zlo": -0.5 * lz, "zhi": 0.5 * lz},
        "atom_ids": atom_ids,
        "mol_ids": mol_ids,
        "atom_types": atom_types,
        "xs": xs,
        "ys": ys,
        "zs": zs,
        "bond_types": bond_types,
        "bond_a1": bond_a1,
        "bond_a2": bond_a2,
        "atom_counts_by_type": {
            t: int(np.count_nonzero(atom_types == t)) for t in range(1, 5)
        },
    }


def write_lammps_data_file(topology: Dict[str, Any], data_path: Path) -> Path:
    """Write a LAMMPS data.rve file (atom_style bond, units metal)."""
    data_path = Path(data_path)
    data_path.parent.mkdir(parents=True, exist_ok=True)

    box = topology["box_angstrom"]
    mass_scale = float(topology["stride"] ** 2)

    lines: List[str] = [
        "LAMMPS data file for 2D coarse-grained mixed-dimensional (0D-3D) RVE",
        "",
        f"{topology['n_atoms']} atoms",
        f"{topology['n_bonds']} bonds",
        "",
        "4 atom types",
        "8 bond types",
        "",
        f"{box['xlo']:.6f} {box['xhi']:.6f} xlo xhi",
        f"{box['ylo']:.6f} {box['yhi']:.6f} ylo yhi",
        f"{box['zlo']:.6f} {box['zhi']:.6f} zlo zhi",
        "",
        "Masses",
        "",
    ]
    for t in range(1, 5):
        base_mass, name = ATOM_MASSES[t]
        lines.append(f"{t} {base_mass * mass_scale:.6f} # {name}")

    lines.extend(["", "Atoms # bond", ""])

    atom_lines = [
        f"{aid} {mid} {at} {x:.6f} {y:.6f} {z:.6f}"
        for aid, mid, at, x, y, z in zip(
            topology["atom_ids"].tolist(),
            topology["mol_ids"].tolist(),
            topology["atom_types"].tolist(),
            topology["xs"].tolist(),
            topology["ys"].tolist(),
            topology["zs"].tolist(),
        )
    ]
    lines.extend(atom_lines)

    if topology["n_bonds"] > 0:
        lines.extend(["", "Bonds", ""])
        bond_lines = [
            f"{bid} {bt} {a1} {a2}"
            for bid, bt, a1, a2 in zip(
                range(1, topology["n_bonds"] + 1),
                topology["bond_types"].tolist(),
                topology["bond_a1"].tolist(),
                topology["bond_a2"].tolist(),
            )
        ]
        lines.extend(bond_lines)

    lines.append("")
    data_path.write_text("\n".join(lines), encoding="utf-8")
    return data_path


def write_lammps_input_script(
    script_path: Path,
    data_filename: str = "data.rve",
    output_dat_filename: str = "stress_strain.dat",
    stride: int = DEFAULT_STRIDE,
    vel_seed: int = DEFAULT_VEL_SEED,
    write_trajectory: bool = False,
) -> Path:
    """Write LAMMPS in.compress implementing the relaxed 32-step compression protocol up to 0.60."""
    script_path = Path(script_path)
    script_path.parent.mkdir(parents=True, exist_ok=True)

    scale = float(stride)
    r0_orth = PIXEL_SIZE_ANGSTROM * scale
    r0_diag = r0_orth * math.sqrt(2.0)
    cutoff = LJ_CUTOFF_A * scale
    # Since bead mass scales as stride^2 while harmonic K is constant, T_vib ~ sqrt(m/K) ~ stride
    dt_ps = TIMESTEP_PS * scale
    tdamp_ps = TDAMP_PS * scale

    pair_lines = []
    for (i, j), (eps, sig) in sorted(LJ_PAIR_PARAMS.items()):
        pair_lines.append(f"pair_coeff      {i} {j} {eps:.6f} {sig * scale:.6f} {cutoff:.6f}")

    bond_lines = []
    for t in range(1, 5):
        k_orth = BOND_K_ORTH[t]
        bond_lines.append(f"bond_coeff      {t} {k_orth:.6f} {r0_orth:.6f}")
    for t in range(1, 5):
        k_diag = 0.5 * BOND_K_ORTH[t]
        bond_lines.append(f"bond_coeff      {t + 4} {k_diag:.6f} {r0_diag:.6f}")

    dump_block = (
        "dump            dtraj all custom 100 compress.lammpstrj id mol type x y z"
        if write_trajectory
        else "# dump          dtraj all custom 100 compress.lammpstrj id mol type x y z"
    )

    script = f"""# ------------------------------------------------------------------------------
# LAMMPS Input Script: 2D Coarse-Grained Mixed-Dimensional (0D-3D) Compression
# Protocol: Zero-stress CG relaxation + 32-point uniaxial y-compression (0 -> 0.60)
#           with per-step damped CG minimization & baseline subtraction
#           (matching quasi-static relaxation in Section 4.4 of Buehler 2023)
# Reference: phase1_mixed_dim/ASSUMPTIONS.md (stride={stride}, a0={r0_orth:.1f} A, Lz=5.0 A)
# ------------------------------------------------------------------------------

units           metal
dimension       2
boundary        p p p
atom_style      bond

read_data       {data_filename}

# --- Non-bonded & inter-dimensional Lennard-Jones 12-6 potential ---
pair_style      lj/cut {cutoff:.6f}
pair_modify     shift yes
{chr(10).join(pair_lines)}

# --- Intra-filler harmonic bonds (types 1-4 orthogonal, 5-8 diagonal) ---
bond_style      harmonic
{chr(10).join(bond_lines)}
special_bonds   lj 0.0 1.0 1.0

# --- Neighbor list and 2D enforcement ---
neighbor        {2.0 * scale:.4f} bin
neigh_modify    delay 0 every 1 check yes
fix             f2d all enforce2d

# --- Stage 1: Initial zero-stress reference relaxation (CG -> damped anneal -> CG) ---
# Relaxes initial pixel-grid overlaps & interfacial contacts at fixed RVE porosity
min_style       cg
minimize        1.0e-6 1.0e-8 {MIN_MAXITER_INIT} {MIN_MAXEVAL_INIT}

timestep        {dt_ps:.4f}
velocity        all create {ANNEAL_START_K:.1f} {int(vel_seed)} dist gaussian mom yes rot no
velocity        all set NULL NULL 0.0
fix             fnve all nve
fix             flang all langevin {ANNEAL_START_K:.1f} {TEMPERATURE_K:.1f} {tdamp_ps:.4f} {int(vel_seed) + 1} zero yes
run             {EQUIL_STEPS}
unfix           flang
unfix           fnve

min_style       cg
minimize        1.0e-6 1.0e-8 {MIN_MAXITER_INIT} {MIN_MAXEVAL_INIT}
reset_timestep  0

thermo          100
thermo_style    custom step temp pe ke etotal lx ly pxx pyy
{dump_block}

# --- Stage 2: 32-point uniaxial y-compression (strain 0.00 -> {MAX_COMPRESSIVE_STRAIN:.2f}) ---
variable        ly0_raw equal ly
variable        ly0 equal ${{ly0_raw}}
variable        max_strain equal {MAX_COMPRESSIVE_STRAIN:.6f}
variable        n_inc equal {NUM_COMPRESS_INCREMENTS}
variable        dy_step equal -${{ly0}}*${{max_strain}}/${{n_inc}}

# Engineering compressive strain & baseline-corrected stress (1 bar = 0.1 MPa)
variable        eps_yy equal (${{ly0}}-ly)/${{ly0}}
variable        sig_raw equal pyy*0.1

# Record relaxed reference state at eps = 0 and subtract residual baseline s0
run             0
variable        s0_raw equal v_sig_raw
variable        s0 equal ${{s0_raw}}
variable        sig_corr equal v_sig_raw-${{s0}}

print           "# step_idx strain stress_yy_MPa stress_raw_MPa" file {output_dat_filename} screen no
variable        e0 equal v_eps_yy
variable        sc0 equal v_sig_corr
print           "0 ${{e0}} ${{sc0}} ${{s0}}" append {output_dat_filename} screen no

# Gentle low-T Langevin damping during incremental deformation ramps
fix             fnve all nve
fix             flang all langevin {TEMPERATURE_K:.1f} {TEMPERATURE_K:.1f} {tdamp_ps:.4f} {int(vel_seed) + 2} zero yes

# 31 incremental compression + damped CG minimization steps (k = 1..31 -> 32 points)
label           loop_compress
variable        k loop {NUM_COMPRESS_INCREMENTS}
  fix           fdef all deform 1 y delta 0.0 ${{dy_step}} remap x units box
  run           {DEFORM_STEPS_PER_INC}
  unfix         fdef
  min_style     cg
  minimize      1.0e-5 1.0e-7 {MIN_MAXITER_STEP} {MIN_MAXEVAL_STEP}
  variable      ek equal v_eps_yy
  variable      sck equal v_sig_corr
  variable      srk equal v_sig_raw
  print         "${{k}} ${{ek}} ${{sck}} ${{srk}}" append {output_dat_filename} screen no
next            k
jump            SELF loop_compress

unfix           flang
unfix           fnve
unfix           f2d
print           "Compression protocol complete: 32 points written to {output_dat_filename}"
"""
    script_path.write_text(script, encoding="utf-8")
    return script_path


def format_stresses_for_csv(stresses: Sequence[float]) -> str:
    """Format a 32-point stress sequence for ast.literal_eval compatibility."""
    if len(stresses) != NUM_STRAIN_POINTS:
        raise ValueError(
            f"Expected exactly {NUM_STRAIN_POINTS} stress points, got {len(stresses)}"
        )
    return "[" + ", ".join(f"{float(v):.8e}" for v in stresses) + "]"


def parse_stress_strain_dat(
    dat_path: Path,
) -> Tuple[List[float], List[float], str]:
    """Parse LAMMPS stress_strain.dat into 32-point (strains, stresses, csv_string)."""
    dat_path = Path(dat_path)
    strains: List[float] = []
    stresses: List[float] = []
    for raw_line in dat_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 3:
            continue
        strains.append(float(parts[1]))
        stresses.append(float(parts[2]))
    if len(stresses) != NUM_STRAIN_POINTS:
        raise ValueError(
            f"Expected {NUM_STRAIN_POINTS} rows in {dat_path}, found {len(stresses)}"
        )
    return strains, stresses, format_stresses_for_csv(stresses)


def detect_lammps_executable() -> Optional[str]:
    """Return the first LAMMPS binary found on PATH, or None if unavailable."""
    for candidate in ("lmp", "lmp_serial", "lmp_mpi", "lammps"):
        found = shutil.which(candidate)
        if found is not None:
            return found
    return None


def rve_to_lammps(
    rve_4ch: np.ndarray,
    out_dir: Path,
    stride: int = DEFAULT_STRIDE,
    vel_seed: int = DEFAULT_VEL_SEED,
    run_lammps: bool = False,
    lammps_exe: Optional[str] = None,
    write_trajectory: bool = False,
    timeout_sec: Optional[float] = None,
) -> Dict[str, Any]:
    """Convert a (512, 512, 4) RVE array to data.rve + in.compress and optionally run LAMMPS."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    topology = extract_atoms_and_bonds(rve_4ch, stride=stride)
    data_path = write_lammps_data_file(topology, out_dir / "data.rve")
    script_path = write_lammps_input_script(
        out_dir / "in.compress",
        data_filename="data.rve",
        output_dat_filename="stress_strain.dat",
        stride=stride,
        vel_seed=vel_seed,
        write_trajectory=write_trajectory,
    )

    result: Dict[str, Any] = {
        "status": "inputs_generated",
        "data_file": str(data_path),
        "input_script": str(script_path),
        "n_atoms": topology["n_atoms"],
        "n_bonds": topology["n_bonds"],
        "n_molecules": topology["n_molecules"],
        "atom_counts_by_type": topology["atom_counts_by_type"],
        "stride": topology["stride"],
        "a0_angstrom": topology["a0_angstrom"],
        "box_angstrom": topology["box_angstrom"],
        "vel_seed": int(vel_seed),
        "strain_points": [round(float(e), 6) for e in STRAIN_GRID.tolist()],
        "stress_points_mpa": None,
        "stresses_csv_string": None,
    }

    if run_lammps:
        exe = lammps_exe or detect_lammps_executable()
        if exe is None:
            result["status"] = "lammps_not_found"
            return result
        result["lammps_executable"] = exe
        try:
            proc = subprocess.run(
                [exe, "-in", script_path.name],
                cwd=str(out_dir),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            result["status"] = "lammps_timeout"
            result["lammps_returncode"] = -1
            return result
        result["lammps_returncode"] = int(proc.returncode)
        if proc.returncode != 0:
            result["status"] = "lammps_failed"
            result["lammps_stderr_tail"] = proc.stderr[-1000:]
            return result
        dat_path = out_dir / "stress_strain.dat"
        strains, stresses, csv_str = parse_stress_strain_dat(dat_path)
        result["status"] = "completed"
        result["strain_points"] = strains
        result["stress_points_mpa"] = stresses
        result["stresses_csv_string"] = csv_str

    return result


def audit_dataset_consistency(
    master_csv: Path,
    dataset_root: Path,
    stride: int = DEFAULT_STRIDE,
    max_atom_rel_err: float = 0.08,
    max_check_rows: Optional[int] = None,
) -> Dict[str, Any]:
    """Audit dataset_master.csv rows against current rve_to_lammps topology & v2 protocol.

    Detects stale rows simulated under older pooling (e.g. occ > 0 dilation before f133458)
    or mismatched stride by comparing recorded `n_atoms` against `extract_atoms_and_bonds`
    at `stride`, and verifying the v2 zero-baseline header in `stress_strain.dat` if present.
    """
    import pandas as pd

    master_csv = Path(master_csv)
    dataset_root = Path(dataset_root)
    df = pd.read_csv(master_csv)
    if max_check_rows is not None:
        df_iter = df.iloc[:max_check_rows]
    else:
        df_iter = df

    mismatched_ids: List[int] = []
    reasons_by_id: Dict[int, str] = {}
    checked = 0

    for _, row in df_iter.iterrows():
        sid = int(row["sample_id"])
        rec_stride = int(row["lammps_stride"]) if "lammps_stride" in row and not pd.isna(row["lammps_stride"]) else -1
        rec_atoms = int(row["n_atoms"]) if "n_atoms" in row and not pd.isna(row["n_atoms"]) else -1
        reasons: List[str] = []

        if rec_stride != -1 and rec_stride != int(stride):
            reasons.append(f"stride={rec_stride}!={stride}")

        arr_rel = row.get("rve_array", None)
        if isinstance(arr_rel, str) and arr_rel:
            arr_path = dataset_root / arr_rel
            if arr_path.exists():
                rve_4ch = np.load(arr_path)
                topo = extract_atoms_and_bonds(rve_4ch, stride=stride)
                exp_atoms = int(topo["n_atoms"])
                if rec_atoms > 0:
                    rel_err = abs(rec_atoms - exp_atoms) / max(float(exp_atoms), 1.0)
                    if rel_err > max_atom_rel_err:
                        reasons.append(f"n_atoms={rec_atoms} vs expected={exp_atoms} ({100.0*rel_err:.1f}% diff)")
                elif "n_atoms" in row:
                    reasons.append(f"unverified_n_atoms={rec_atoms} (expected={exp_atoms})")
                checked += 1

        # Catch pre-f133458 occ>0 dilation outliers on pure_0d / pure_1d even if n_atoms was missing
        regime = str(row.get("regime", ""))
        e_val = float(row["youngs_modulus"]) if "youngs_modulus" in row and not pd.isna(row["youngs_modulus"]) else 0.0
        phi_tot = float(row["phi_total"]) if "phi_total" in row and not pd.isna(row["phi_total"]) else 0.0
        if regime == "pure_0d" and phi_tot < 0.38 and e_val > 1500.0:
            reasons.append(f"anomalous_pure_0d_E={e_val:.1f}MPa_at_phi={phi_tot:.3f}")
        elif regime == "pure_1d" and phi_tot < 0.25 and e_val > 1000.0:
            reasons.append(f"anomalous_pure_1d_E={e_val:.1f}MPa_at_phi={phi_tot:.3f}")

        dat_path = dataset_root / "lammps_runs" / f"sample_{sid:05d}" / "stress_strain.dat"
        if dat_path.exists():
            first_line = dat_path.read_text(encoding="utf-8").splitlines()[0].strip()
            if first_line != "# step_idx strain stress_yy_MPa stress_raw_MPa":
                reasons.append("v1_stress_strain_dat_header")

        if reasons:
            mismatched_ids.append(sid)
            reasons_by_id[sid] = "; ".join(reasons)

    return {
        "n_total_rows": int(len(df)),
        "n_checked_arrays": int(checked),
        "n_mismatched": int(len(mismatched_ids)),
        "mismatched_sample_ids": mismatched_ids,
        "sample_reasons": dict(list(reasons_by_id.items())[:20]),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert a 512x512x4 uint8 RVE .npy array into LAMMPS data.rve and in.compress."
    )
    parser.add_argument("rve_npy", type=Path, help="Path to (512, 512, 4) uint8 .npy file.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("phase1_mixed_dim/data/lammps_out"),
        help="Output directory for data.rve and in.compress.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=DEFAULT_STRIDE,
        help=f"Spatial coarsening stride (default {DEFAULT_STRIDE} -> 2.0 nm/bead).",
    )
    parser.add_argument("--vel-seed", type=int, default=DEFAULT_VEL_SEED)
    parser.add_argument(
        "--run-lammps",
        action="store_true",
        help="Execute LAMMPS if available and parse the 32-point stress-strain curve.",
    )
    parser.add_argument("--lammps-exe", type=str, default=None)
    parser.add_argument("--write-trajectory", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    rve_4ch = np.load(args.rve_npy)
    res = rve_to_lammps(
        rve_4ch=rve_4ch,
        out_dir=args.out_dir,
        stride=args.stride,
        vel_seed=args.vel_seed,
        run_lammps=args.run_lammps,
        lammps_exe=args.lammps_exe,
        write_trajectory=args.write_trajectory,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
