# Phase 1 Mixed-Dimensional (0D–3D) RVE & Coarse-Grained LAMMPS Assumptions

This document records all physical, geometric, data-contract, and simulation assumptions governing the Phase 1 mixed-dimensional (0D/1D/2D/3D) nanocomposite microstructure generator ([`generate_0d3d_rve.py`](./generate_0d3d_rve.py)), the pixel-to-LAMMPS converter ([`rve_to_lammps.py`](./rve_to_lammps.py)), and the pilot verification suite ([`verify_pilot.py`](./verify_pilot.py)).

All parameters below are mirrored verbatim as named constants in [`generate_0d3d_rve.py`](./generate_0d3d_rve.py) and [`rve_to_lammps.py`](./rve_to_lammps.py) to ensure zero drift between documentation and execution.

---

## 1. Compatibility Contract with Existing Notebooks

To plug directly into [`VQ_VAE_Microstructure.ipynb`](../VQ_VAE_Microstructure.ipynb), [`HierarchicalDesignDIffusion_GetMicrostructure.ipynb`](../HierarchicalDesignDIffusion_GetMicrostructure.ipynb), and [`HierarchicalDesignDIffusion_GetStressStrain.ipynb`](../HierarchicalDesignDIffusion_GetStressStrain.ipynb):

| Contract Item | Existing Notebook Expectation | Phase 1 Implementation |
| :--- | :--- | :--- |
| **Image resolution** | `im_res_VAE = 512` ($512 \times 512$) | Exact $512 \times 512$ pixels |
| **Image mode / channels** | `Image.open(...).convert('RGB')`, `input_dim = 3` | 3-channel 8-bit RGB composite PNG + raw `(512, 512, 4)` `uint8` `.npy` array |
| **Pixel value normalization** | `ToTensor()` $\to [0, 1]$, then `scale_image(x) = 2x - 1` $\to [-1, 1]$ | RGB PNG values in `{0, 255}` |
| **Metadata CSV columns** | `df["microstructure"]` (relative PNG path), `df["stresses"]` (Python list string parsed by `ast.literal_eval`, length `max_l = 32`) | Includes `microstructure`, `rve_array`, `phi_0d`, `phi_1d`, `phi_2d`, `phi_3d`, `phi_total`, `seed`, `p_anti_restack`, and `stresses` (populated after LAMMPS execution) |
| **Stress–strain vector length** | `max_l = 32`, `max_length = 32` | 32-point compressive stress–strain protocol ($\varepsilon_0 = 0.00 \to \varepsilon_{31} = 0.60$) |

> **Note on strain endpoint**: The original notebooks define a fixed reference strain vector `strain = [i * 0.02 for i in range(32)]` ($\varepsilon \in [0.00, 0.62]$). Phase 1 preserves the exact 32-point tensor length (`max_l = 32`) while spanning engineering compressive strain $\varepsilon \in [0.00, 0.60]$ in 31 equal increments ($\Delta\varepsilon = 0.60 / 31 \approx 0.019355$).

---

## 2. Spatial Scale, Periodicity, and Channel Encoding

### 2.1 Pixel-to-Nanometer Scale
- **Grid dimensions**: $N_x \times N_y = 512 \times 512\text{ px}$.
- **Pixel resolution**: $\Delta x_{\text{px}} = 0.5\text{ nm/px} = 5.0\text{ \AA/px}$.
- **Physical RVE size**: $L_x = L_y = 256.0\text{ nm} = 2560.0\text{ \AA}$.
- **Effective 2D slab thickness ($z$-dimension in LAMMPS)**: $L_z = 0.5\text{ nm} = 5.0\text{ \AA}$ ($z \in [-2.5, +2.5]\text{ \AA}$), matching a cubic coarse-grained voxel of volume $V_{\text{bead}} = (0.5\text{ nm})^3 = 0.125\text{ nm}^3$.
- **Boundary conditions**: 2D periodic boundary conditions (`p p`) in both procedural RVE generation (all geometric primitives wrap modulo $512$) and LAMMPS (`dimension 2`, `boundary p p p`, `fix enforce2d`).

### 2.2 4-Channel Array & Bijective RGB Composite Encoding
Each RVE is stored as a `(512, 512, 4)` `uint8` array with mutually exclusive binary occupancy (`0` = void, `255` = occupied) so that every occupied pixel maps unambiguously to one filler phase and one LAMMPS atom type ($\sum_{d=0}^3 \phi_d \le 1$):

| Channel | Name | Physical Archetype | LAMMPS Atom Type | RGB Composite Color |
| :---: | :--- | :--- | :---: | :--- |
| `0` | `0D_dots` | Nanoparticles / quantum dots | `1` | Red `(255, 0, 0)` |
| `1` | `1D_tubes` | Carbon nanotubes / nanowires | `2` | Green `(0, 255, 0)` |
| `2` | `2D_sheets` | Graphene / MXene nanosheets (cross-section) | `3` | Blue `(0, 0, 255)` |
| `3` | `3D_flakes` | Faceted micro-flakes / metallic platelets | `4` | Yellow `(255, 255, 0)` |
| — | Void / pore | Open porous space | *(omitted)* | Black `(0, 0, 0)` |

Because the 4 channels are mutually exclusive and mapped to orthogonal/maximally separated corners of the `[0, 255]^3` RGB cube (minimum inter-class Euclidean RGB distance = `255`), the 3-channel RGB PNG used by the VQ-VAE is **bijectively invertible** back to the 4 dimensional channels.

---

## 3. Dimensional Filler Definitions & Procedural Morphology

| Dimension | Geometric Primitive | Size Range (px) | Physical Size (nm) | Aspect Ratio |
| :--- | :--- | :--- | :--- | :--- |
| **0D (`0D_dots`)** | Isotropic circular disk | Radius $r \in [3, 7]$ | Diameter $3.0\text{–}7.0\text{ nm}$ | $1.0$ |
| **1D (`1D_tubes`)** | Curved quadratic-Bezier filament | Length $L \in [60, 160]$, width $w \in [3, 5]$ | $L = 30\text{–}80\text{ nm}$, $w = 1.5\text{–}2.5\text{ nm}$ | $12\text{–}53$ |
| **2D (`2D_sheets`)** | Sinusoidally rippled ribbon/lamella | Length $L \in [100, 220]$, thickness $t \in [4, 7]$, ripple amp $A \in [1.5, 4.5]$ | $L = 50\text{–}110\text{ nm}$, $t = 2.0\text{–}3.5\text{ nm}$ | $14\text{–}55$ |
| **3D (`3D_flakes`)** | Irregular faceted polygon (6–10 vertices, $\pm 30\%$ radial modulation) | Equivalent diameter $D \in [26, 60]$ | $13.0\text{–}30.0\text{ nm}$ | $1.2\text{–}2.4$ |

### 3.1 Placement Order and Clearance Rules
1. **3D flakes** are placed first (largest bulk exclusions) with strict non-overlap and a `1 px` clearance shell between distinct 3D flakes so separate flakes do not artificially fuse into one bonded body.
2. **2D sheets** are placed second, enforcing a `1 px` non-overlap clearance from existing 3D flakes and other 2D sheets (preserving distinct sheet identities for inter-sheet LJ interactions).
3. **1D tubes** and **0D dots** are placed third/fourth with strict non-overlap against occupied pixels.

### 3.2 Anti-Restacking Nucleation Mechanism
In pure 2D nanosheet assemblies, strong $\pi$–$\pi$ attraction causes parallel restacking into dense bundles. Introducing 0D dots or 1D tubes acts as steric intercalation spacers that disrupt restacking:

- **Baseline 2D restacking probability**: $p_{\text{restack},0} = 0.55$. In pure-2D RVEs (when $\phi_{0\text{D,target}} + \phi_{1\text{D,target}} = 0$), each new 2D sheet after the first attempts with probability $p_{\text{restack},0}$ to nucleate parallel to an existing sheet at center-to-center gallery spacing $d_{\text{stack}} \in [8, 12]\text{ px}$ ($4.0\text{–}6.0\text{ nm}$).
- **Anti-restacking nucleation probability**: $p_{\text{anti-restack}} = 0.65$ (default, stored per sample in the metadata CSV).
  1. **Spacer-driven sheet exfoliation**: When 0D/1D spacers are co-present ($\phi_{0\text{D,target}} + \phi_{1\text{D,target}} > 0$), effective 2D restacking probability is reduced to $p_{\text{restack,eff}} = p_{\text{restack},0} \cdot (1 - p_{\text{anti-restack}})$ and restacking gallery spacing expands to $[12, 18]\text{ px}$ ($6.0\text{–}9.0\text{ nm}$).
  2. **Interfacial spacer nucleation**: When placing each 0D dot or 1D tube in an RVE containing 2D sheets, with probability $p_{\text{anti-restack}} = 0.65$ its seed coordinate is sampled from the **2D surface-adjacent spacer band** (morphological dilation ring at distance $d \in [1, 10]\text{ px} = 0.5\text{–}5.0\text{ nm}$ around existing 2D sheets); with probability $1 - p_{\text{anti-restack}} = 0.35$, it is sampled uniformly from all remaining void pixels.

---

## 4. Coarse-Grained LAMMPS Force Field & Pixel-to-Atom Mapping

### 4.1 Unit System and Coordinate Mapping
- **LAMMPS units**: `units metal` (distance: $\text{\AA}$, energy: $\text{eV}$, time: $\text{ps}$, mass: $\text{g/mol}$, pressure/stress: $\text{bar}$ where $1\text{ MPa} = 10\text{ bar}$).
- **Atom style**: `atom_style bond`.
- **Pixel-to-atom mapping**: For stride $s \in \mathbb{Z}^+$ (default $s = 1$, preserving full $512 \times 512$ resolution with lattice spacing $a_0 = 5.0 \cdot s\text{ \AA}$), each occupied pixel at row $r \in [0, N_y-1]$ and column $c \in [0, N_x-1]$ becomes one coarse-grained bead at:
  $$x = (c + 0.5)\,a_0, \qquad y = (N_y - 1 - r + 0.5)\,a_0, \qquad z = 0.0$$
  Row inversion maps the top of the image ($r = 0$) to $+y$ so MD trajectories match visual image orientation.

### 4.2 Coarse-Grained Bead Masses
Each bead represents a $0.125\text{ nm}^3$ ($s=1$) coarse-grained element (scaled by $s^2$ if downsampled):

| Atom Type | Filler Phase | Bead Mass $m_i$ (g/mol) | Effective Bulk Density ($\text{g/cm}^3$) |
| :---: | :--- | :---: | :---: |
| `1` | `0D_dots` | `240.0` | `3.19` |
| `2` | `1D_tubes` | `120.0` | `1.59` |
| `3` | `2D_sheets` | `160.0` | `2.13` |
| `4` | `3D_flakes` | `320.0` | `4.25` |

### 4.3 Intra-Filler Harmonic Bond Potential (`bond_style harmonic`)
Intra-filler covalent/elastic cohesion is modeled with harmonic springs $E_{\text{bond}}(r) = K\,(r - r_0)^2$ between periodic 8-connected neighbor pixels belonging to the **same filler channel**. Including both orthogonal ($r_0 = a_0$) and diagonal ($r_0 = \sqrt{2}\,a_0$) springs with $K_{\text{diag}} = K_{\text{orth}} / 2$ provides nonzero 2D shear rigidity and avoids zero-energy square-grid collapse.

| Bond Type | Connectivity | Phase | Equilibrium Length $r_0$ ($\text{\AA}$, $s=1$) | Stiffness $K$ ($\text{eV/\AA}^2$) |
| :---: | :--- | :--- | :---: | :---: |
| `1` | Orthogonal (4-conn) | `0D_dots` | `5.000000` | `3.50` |
| `2` | Orthogonal (4-conn) | `1D_tubes` | `5.000000` | `6.00` |
| `3` | Orthogonal (4-conn) | `2D_sheets` | `5.000000` | `5.00` |
| `4` | Orthogonal (4-conn) | `3D_flakes` | `5.000000` | `4.00` |
| `5` | Diagonal (8-conn) | `0D_dots` | `7.071068` | `1.75` |
| `6` | Diagonal (8-conn) | `1D_tubes` | `7.071068` | `3.00` |
| `7` | Diagonal (8-conn) | `2D_sheets` | `7.071068` | `2.50` |
| `8` | Diagonal (8-conn) | `3D_flakes` | `7.071068` | `2.00` |

- `special_bonds lj 0.0 1.0 1.0` excludes 1–2 harmonically bonded pairs from non-bonded LJ forces so intra-filler elasticity is controlled cleanly by the harmonic springs.

### 4.4 Inter-Dimensional & Non-Bonded Lennard-Jones Potential (`pair_style lj/cut`)
All non-bonded intra-dimensional contacts (e.g., sheet-to-sheet restacking, tube-to-tube bundling) and all inter-dimensional interfaces (e.g., 0D-to-2D spacer pinning, 1D-to-2D load bridging) interact via shifted 12–6 Lennard-Jones potentials:
$$V_{\text{LJ}}(r) = 4\varepsilon_{ij}\left[\left(\frac{\sigma_{ij}}{r}\right)^{12} - \left(\frac{\sigma_{ij}}{r}\right)^{6}\right], \qquad r < r_c = 12.5\text{ \AA} \quad (\text{with }\texttt{pair\_modify shift yes})$$

The baseline self-diameter is chosen as $\sigma_0 = a_0 / 2^{1/6} = 4.454494\text{ \AA}$ so the LJ minimum lies at $r_{\min} = 5.0\text{ \AA} = a_0$, minimizing initial overlap stress at $t = 0$. Cross-dimensional spacer pairs `(1, 3)` and `(2, 3)` use a slightly enlarged $\sigma_{ij} = 4.60\text{ \AA}$ ($r_{\min} \approx 5.16\text{ \AA}$) and elevated adhesion $\varepsilon_{ij}$ to model steric gallery propping and interfacial load transfer.

| Pair $(i, j)$ | Interface | $\varepsilon_{ij}$ (eV) | $\sigma_{ij}$ ($\text{\AA}$) | Cutoff $r_c$ ($\text{\AA}$) | Physical Role |
| :---: | :--- | :---: | :---: | :---: | :--- |
| `(1, 1)` | 0D–0D | `0.040` | `4.4545` | `12.5` | Weak nanoparticle dispersion |
| `(2, 2)` | 1D–1D | `0.065` | `4.4545` | `12.5` | Tube–tube van der Waals bundling |
| `(3, 3)` | 2D–2D | `0.110` | `4.4545` | `12.5` | Strong $\pi$–$\pi$ sheet restacking |
| `(4, 4)` | 3D–3D | `0.055` | `4.4545` | `12.5` | Flake–flake steric contact |
| `(1, 2)` | 0D–1D | `0.055` | `4.4545` | `12.5` | Dot–tube interfacial contact |
| `(1, 3)` | 0D–2D | `0.085` | `4.6000` | `12.5` | Anti-restacking dot pinning on 2D sheets |
| `(1, 4)` | 0D–3D | `0.050` | `4.4545` | `12.5` | Dot–flake contact |
| `(2, 3)` | 1D–2D | `0.095` | `4.6000` | `12.5` | Interfacial tube–sheet load bridging |
| `(2, 4)` | 1D–3D | `0.060` | `4.4545` | `12.5` | Tube–flake entanglement |
| `(3, 4)` | 2D–3D | `0.075` | `4.5000` | `12.5` | Sheet–flake interfacial friction |

*(All 4 atom types and 8 bond types are always declared in `data.rve` even for pure single-phase RVEs, ensuring a single invariant `in.compress` force-field definition across all samples.)*

---

## 5. 32-Step Uniaxial Compressive Strain Protocol

1. **Energy Minimization**: Conjugate-gradient (`min_style cg`, `minimize 1.0e-6 1.0e-8 2000 10000`) with `fix enforce2d` to relax initial pixel-grid boundary edges.
2. **NVT Thermal Equilibration**: $T = 300\text{ K}$, timestep $\Delta t = 0.005\text{ ps}$, Nosé–Hoover thermostat (`fix nvt temp 300.0 300.0 0.5`) for `2000` steps ($10\text{ ps}$), zeroing linear momentum (`velocity all zero linear`).
3. **Reference Point ($k = 0$)**: Record initial box length $L_{y,0} = \text{ly}$ and average compressive stress $\sigma_0$ over `500` steps at $\varepsilon_0 = 0.000000$.
4. **31 Incremental Uniaxial $y$-Compression Steps ($k = 1, \dots, 31$)**:
   - Target engineering compressive strain at step $k$:
     $$\varepsilon_k = k \cdot \Delta\varepsilon, \qquad \Delta\varepsilon = \frac{0.60}{31} \approx 0.01935484, \qquad \varepsilon_{31} = 0.600000$$
   - Each increment reduces $L_y$ linearly by $\Delta L_y = -L_{y,0}\,\Delta\varepsilon$ via `fix deform all y delta 0.0 ${dy_step} remap x units box` over `N_deform = 1000` steps ($5.0\text{ ps}$), while keeping $L_x$ fixed (plane-strain lateral confinement, matching the confined compression boundary condition) and maintaining $T = 300\text{ K}$.
   - Following each deformation ramp, `fix deform` is removed (`unfix`) and the system relaxes/averages for `N_relax = 500` steps ($2.5\text{ ps}$) to evaluate quasi-equilibrated virial stress.
   - **Stress sign convention and units**: In LAMMPS `units metal`, `pyy` is reported in bars with positive values corresponding to compression. Engineering compressive stress in MPa is therefore computed as:
     $$\sigma_{yy,k}\;(\text{MPa}) = 0.1 \times \langle P_{yy} \rangle_k$$
     and written at each of the 32 points ($k = 0, \dots, 31$) to `stress_strain.dat`.

---

## 6. Reproducibility & Random Seeds

- Every procedural RVE is generated using an isolated `numpy.random.Generator` initialized via `np.random.default_rng(seed)` — global NumPy/Python RNG state is never mutated.
- The 8 pilot verification samples use deterministic sequential seeds `1000..1007` (see [`verify_pilot.py`](./verify_pilot.py)):
  - `1000`: Pure 0D (`phi_0d = 0.20`)
  - `1001`: Pure 1D (`phi_1d = 0.22`)
  - `1002`: Pure 2D (`phi_2d = 0.25`)
  - `1003`: Pure 3D (`phi_3d = 0.30`)
  - `1004`: Hybrid 0D + 2D (`phi_0d = 0.08, phi_2d = 0.20`)
  - `1005`: Hybrid 1D + 2D (`phi_1d = 0.12, phi_2d = 0.18`)
  - `1006`: Hybrid 0D + 1D + 2D (`phi_0d = 0.06, phi_1d = 0.10, phi_2d = 0.14`)
  - `1007`: Hybrid 0D + 1D + 2D + 3D (`phi_0d = 0.05, phi_1d = 0.08, phi_2d = 0.10, phi_3d = 0.12`)
- LAMMPS thermal velocity initialization uses a deterministic seed (`lammps_vel_seed = 4928459`, configurable per sample in `rve_to_lammps.py`).
- All software versions, constants, and generated file hashes/metrics are captured in `provenance_manifest.json` upon running [`verify_pilot.py`](./verify_pilot.py).
