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

### 4.1 Unit System, Spatial Coarsening (`stride = 4`), and Coordinate Mapping
- **LAMMPS units**: `units metal` (distance: $\text{\AA}$, energy: $\text{eV}$, time: $\text{ps}$, mass: $\text{g/mol}$, pressure/stress: $\text{bar}$ where $1\text{ MPa} = 10\text{ bar}$).
- **Atom style**: `atom_style bond`.
- **Default spatial coarsening (`stride = 4`)**: While full $512 \times 512$ RGB composites and `.npy` arrays are always preserved for VQ-VAE/diffusion training, LAMMPS coarse-graining defaults to **`stride = 4`** ($128 \times 128$ CG grid, bead spacing $a_0 = 5.0 \cdot s = 20.0\text{ \AA} = 2.0\text{ nm/bead}$, configurable via `--stride`). Coarsening uses **25%-occupancy dominant-phase pooling** ($\ge 4/16$ occupied pixels per $4 \times 4$ block) so thin $3\text{ px}$ 1D tubes and $4\text{ px}$ 2D sheets remain mechanically continuous without 1-pixel edge dilation bloat.
- **Stride-invariant slab thickness**: Out-of-plane box thickness is held fixed at $L_z = 5.0\text{ \AA}$ ($z \in [-2.5, +2.5]\text{ \AA}$) regardless of `stride`, while bead mass scales as $s^2$ (`16×` at `stride = 4`). Both effective bulk mass density $\rho = m / (a_0^2 L_z)$ and 2D elastic modulus $E_{2\text{D}} \sim K / L_z$ remain invariant across strides.
- **Pixel-to-atom mapping**: Each occupied coarse-grained cell at row $r \in [0, N_y-1]$ and column $c \in [0, N_x-1]$ becomes one coarse-grained bead at:
  $$x = (c + 0.5)\,a_0, \qquad y = (N_y - 1 - r + 0.5)\,a_0, \qquad z = 0.0$$
  Row inversion maps the top of the image ($r = 0$) to $+y$ so MD trajectories match visual image orientation.

### 4.2 Coarse-Grained Bead Masses
Base bead masses below correspond to a $0.125\text{ nm}^3$ element at $s=1$ and scale by $s^2$ (`×16` at default $s = 4$) to preserve constant bulk density at fixed $L_z = 5.0\text{ \AA}$:

| Atom Type | Filler Phase | Base Mass ($s=1$, g/mol) | Default Mass ($s=4$, g/mol) | Effective Bulk Density ($\text{g/cm}^3$) |
| :---: | :--- | :---: | :---: | :---: |
| `1` | `0D_dots` | `240.0` | `3840.0` | `3.19` |
| `2` | `1D_tubes` | `120.0` | `1920.0` | `1.59` |
| `3` | `2D_sheets` | `160.0` | `2560.0` | `2.13` |
| `4` | `3D_flakes` | `320.0` | `5120.0` | `4.25` |

### 4.3 Intra-Filler Harmonic Bond Potential (`bond_style harmonic`)
Intra-filler covalent/elastic cohesion is modeled with harmonic springs $E_{\text{bond}}(r) = K\,(r - r_0)^2$ between periodic 8-connected neighbor cells belonging to the **same filler channel**. Including both orthogonal ($r_0 = a_0$) and diagonal ($r_0 = \sqrt{2}\,a_0$) springs with $K_{\text{diag}} = K_{\text{orth}} / 2$ provides nonzero 2D shear rigidity and avoids zero-energy square-grid collapse.

| Bond Type | Connectivity | Phase | $r_0$ ($s=1$, $\text{\AA}$) | $r_0$ ($s=4$, $\text{\AA}$) | Stiffness $K$ ($\text{eV/\AA}^2$) |
| :---: | :--- | :--- | :---: | :---: | :---: |
| `1` | Orthogonal (4-conn) | `0D_dots` | `5.000000` | `20.000000` | `3.50` |
| `2` | Orthogonal (4-conn) | `1D_tubes` | `5.000000` | `20.000000` | `6.00` |
| `3` | Orthogonal (4-conn) | `2D_sheets` | `5.000000` | `20.000000` | `5.00` |
| `4` | Orthogonal (4-conn) | `3D_flakes` | `5.000000` | `20.000000` | `4.00` |
| `5` | Diagonal (8-conn) | `0D_dots` | `7.071068` | `28.284271` | `1.75` |
| `6` | Diagonal (8-conn) | `1D_tubes` | `7.071068` | `28.284271` | `3.00` |
| `7` | Diagonal (8-conn) | `2D_sheets` | `7.071068` | `28.284271` | `2.50` |
| `8` | Diagonal (8-conn) | `3D_flakes` | `7.071068` | `28.284271` | `2.00` |

- `special_bonds lj 0.0 1.0 1.0` excludes 1–2 harmonically bonded pairs from non-bonded LJ forces so intra-filler elasticity is controlled cleanly by the harmonic springs.

### 4.4 Inter-Dimensional & Non-Bonded Lennard-Jones Potential (`pair_style lj/cut`)
All non-bonded intra-dimensional contacts (e.g., sheet-to-sheet restacking, tube-to-tube bundling) and all inter-dimensional interfaces (e.g., 0D-to-2D spacer pinning, 1D-to-2D load bridging) interact via shifted 12–6 Lennard-Jones potentials:
$$V_{\text{LJ}}(r) = 4\varepsilon_{ij}\left[\left(\frac{\sigma_{ij}}{r}\right)^{12} - \left(\frac{\sigma_{ij}}{r}\right)^{6}\right], \qquad r < r_c = 12.5 \cdot s\text{ \AA} \quad (\text{with }\texttt{pair\_modify shift yes})$$

Both $\sigma_{ij}$ and cutoff $r_c$ scale linearly with stride $s$ (`50.0 Å` cutoff at default `s = 4`). The baseline self-diameter is $\sigma_0 = a_0 / 2^{1/6}$ (`4.4545 Å` at `s = 1`, `17.8180 Å` at `s = 4`) so the LJ minimum lies exactly at $r_{\min} = a_0$, minimizing initial overlap stress at $t = 0$. Cross-dimensional spacer pairs `(1, 3)` and `(2, 3)` use a slightly enlarged base $\sigma_{ij} = 4.60\text{ \AA}$ ($18.40\text{ \AA}$ at `s = 4`) and elevated adhesion $\varepsilon_{ij}$ to model steric gallery propping and interfacial load transfer.

| Pair $(i, j)$ | Interface | $\varepsilon_{ij}$ (eV) | Base $\sigma_{ij}$ ($s=1$, $\text{\AA}$) | Default $\sigma_{ij}$ ($s=4$, $\text{\AA}$) | Physical Role |
| :---: | :--- | :---: | :---: | :---: | :--- |
| `(1, 1)` | 0D–0D | `0.040` | `4.4545` | `17.8180` | Weak nanoparticle dispersion |
| `(2, 2)` | 1D–1D | `0.065` | `4.4545` | `17.8180` | Tube–tube van der Waals bundling |
| `(3, 3)` | 2D–2D | `0.110` | `4.4545` | `17.8180` | Strong $\pi$–$\pi$ sheet restacking |
| `(4, 4)` | 3D–3D | `0.055` | `4.4545` | `17.8180` | Flake–flake steric contact |
| `(1, 2)` | 0D–1D | `0.055` | `4.4545` | `17.8180` | Dot–tube interfacial contact |
| `(1, 3)` | 0D–2D | `0.085` | `4.6000` | `18.4000` | Anti-restacking dot pinning on 2D sheets |
| `(1, 4)` | 0D–3D | `0.050` | `4.4545` | `17.8180` | Dot–flake contact |
| `(2, 3)` | 1D–2D | `0.095` | `4.6000` | `18.4000` | Interfacial tube–sheet load bridging |
| `(2, 4)` | 1D–3D | `0.060` | `4.4545` | `17.8180` | Tube–flake entanglement |
| `(3, 4)` | 2D–3D | `0.075` | `4.5000` | `18.0000` | Sheet–flake interfacial friction |

*(All 4 atom types and 8 bond types are always declared in `data.rve` even for pure single-phase RVEs, ensuring a single invariant `in.compress` force-field definition across all samples.)*

---

## 5. Zero-Stress Reference State & 32-Step Compressive Strain Protocol

To prevent initial thermal pre-stress and residual grid-edge overlap artifacts from producing negative apparent moduli at $\varepsilon \in [0.00, 0.10]$, the simulation uses a quasi-static damped-minimization compression protocol (consistent with Section 4.4 of Buehler 2023) while keeping the RVE box fixed during initial relaxation so designed porosity $\phi_{\text{total}}$ is preserved:

1. **Stage 1 — Initial Zero-Stress Reference Relaxation ($\varepsilon = 0$)**:
   - **Pre-minimization**: Conjugate-gradient minimization (`min_style cg`, `minimize 1.0e-6 1.0e-8 800 3000`) with `fix enforce2d` to eliminate initial grid-edge overlaps.
   - **Gentle damped anneal**: Brief low-temperature Langevin quench from $50\text{ K} \to 10\text{ K}$ (`fix nve` + `fix langevin`, `150` steps, scaled timestep $\Delta t = 0.005 \cdot s = 0.020\text{ ps}$ at $s=4$, since $T_{\text{vib}} \propto \sqrt{m/K} \propto s$) to break symmetric metastable contacts.
   - **Post-anneal CG minimization**: Second CG minimization (`minimize 1.0e-6 1.0e-8 800 3000`) to reach a stationary, noise-free reference configuration at $\varepsilon_0 = 0.00$.
2. **Zero-Baseline Stress Reference ($k = 0$)**:
   - Record reference box height $L_{y,0} = \text{ly}$ and residual reference pressure $\sigma_0 = 0.1 \times P_{yy}(\varepsilon = 0)$ (MPa, where $1\text{ bar} = 0.1\text{ MPa}$ and $P_{yy} > 0$ in compression).
   - Define the baseline-corrected engineering compressive stress at every step $k = 0, \dots, 31$:
     $$\sigma_{\text{corr}}(\varepsilon_k) = \sigma_{yy}(\varepsilon_k) - \sigma_0 \qquad \bigl(\sigma_{\text{corr}}(0) \equiv 0\bigr)$$
   - Both $\sigma_{\text{corr}}$ (`stress_yy_MPa`, column 3) and raw $\sigma_{yy}$ (`stress_raw_MPa`, column 4) are recorded in `stress_strain.dat`.
3. **Stage 2 — 31 Incremental Compression & Damped Minimization Steps ($k = 1, \dots, 31$)**:
   - Target engineering compressive strain:
     $$\varepsilon_k = k \cdot \Delta\varepsilon, \qquad \Delta\varepsilon = \frac{0.60}{31} \approx 0.01935484, \qquad \varepsilon_{31} = 0.600000$$
   - Each increment compresses $L_y$ linearly by $\Delta L_y = -L_{y,0}\,\Delta\varepsilon$ via `fix deform all y delta 0.0 ${dy_step} remap x units box` over `100` damped Langevin steps ($T = 10\text{ K}$, $L_x$ fixed in plane-strain confinement), followed immediately by `unfix fdef` and gentle CG minimization (`min_style cg`, `minimize 1.0e-5 1.0e-7 150 600`) before recording $\sigma_{\text{corr}}(\varepsilon_k)$.
   - **Effective Elastic Modulus Extraction**: `compute_mechanical_metrics` computes `youngs_modulus` (MPa) via zero-intercept least-squares regression of $\sigma_{\text{corr}}(\varepsilon)$ on the elastic regime $\varepsilon \in [0.00, 0.10]$ (with non-negative compaction-onset fallback if an ultra-sparse disconnected sample exhibits a zero-stress toe region), and compressive toughness $U = \int_0^{0.60} \max(\sigma_{\text{corr}}(\varepsilon), 0)\,d\varepsilon$ ($\text{MJ/m}^3$).
   - **Batch Throughput**: At default `stride = 4` running in local `/tmp/lammps_work/` scratch space, each 32-point simulation completes in **~14–28 seconds** per CPU core (~1.5–2 hours for 2,000 samples across 8 Colab Pro cores).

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

---

## 7. Phase 2 & 3 Generative Pipeline Assumptions (`phase2_3_generative/`)

1. **Shared Leakage-Free Split (`split_indices.json`)**:
   - All $N = 2{,}000$ rows of `dataset_master.csv` are partitioned **once** into 80% train (`1,600`), 10% validation (`200`), and 10% held-out test (`200`) stratified by `regime` (`seed = 42`) and persisted at `/content/drive/MyDrive/0D_3D_Composites/phase2_3_models/split_indices.json`.
   - Phase 2 (VQ-VAE), Phase 3A (Forward Diffusion), and Phase 3B (Inverse Diffusion) consume this exact split so the 200 test RVEs remain strictly unseen across all stages.
2. **Phase 2 — High-Capacity Discrete VQ-VAE Microstructure Tokenizer (`train_vqvae.py`)**:
   - Uses the `HierarchicalDesign` attention VQ-VAE configured for high spatial fidelity and anti-collapse stability: `hidden_dim = 64`, `embedding_dim = 64`, `num_codebook_vectors = 256`, 5 encoder downsampling stages (`chann_enc = [64, 64, 64, 128, 128, 256, 256]`) and 5 decoder upsampling stages (`chann_dec = [256, 256, 128, 128, 64, 64]`), mapping $512 \times 512 \times 3$ RGB RVEs onto a **$16 \times 16$ spatial latent grid** of shape `(64, 16, 16)` (32× spatial downsampling instead of 64×, preserving thin 1D nanotubes and 2D graphene sheets).
   - **Codebook Collapse Safeguards**: Cosine-similarity EMA codebook (`use_cosine_sim = True`, `kmeans_init = True`, `decay = 0.9`, commitment weight $\beta = 0.25$, `orthogonal_reg_weight = 0.0` to avoid conflicting AdamW vs. EMA updates, `threshold_ema_dead_code = 2`), paired with a 3-epoch linear LR warmup to `lr = 3e-4` (followed by cosine decay) and end-of-epoch dead-codebook vector revival that re-seeds unused embeddings from a reservoir of active encoder outputs whenever active codebook utilization falls below `40%`. Per-epoch logs track `vq_loss` and `codebook_used` (active count and percentage out of 256).
   - **VRAM Safeguards & Stale Checkpoint Guard**: Sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before CUDA initialization, uses AMP `bf16` on L4/A100 GPUs with 3-tier VRAM-aware batch sizing (`12` for $\ge 36\text{ GB}$ A100, `4` for $\ge 20\text{ GB}$ L4, `2` for $< 20\text{ GB}$ T4/CPU), and validates checkpoint `state_dict` shapes on startup (clearing incompatible older `hidden_dim=16` artifacts automatically before training).
   - Reconstructed `[0, 1]` RGB images are decoded back into mutually exclusive 4-channel `(512, 512, 4)` `uint8` RVEs via **channel-calibrated, mass-conserving, percolation-preserving decoding** (`dataset_utils.rgb_01_to_rve_4ch`): an achromatic-subtracted orthogonal RGB decomposition separates Void, Red (0D), Green (1D), Blue (2D), and Yellow (3D); crisp Phase 1 PNGs invert bit-exactly, while soft VQ-VAE / inverse-diffusion decoded images use conserved soft-channel mass quantile calibration (with peak-attenuation compensation and 1-px periodic filament closing for thin 1D CNTs and 2D graphene sheets) rather than hard `0.50` Euclidean snapping, preventing `phi_2d` collapse and preserving connected load-bearing backbones for `rve_to_lammps.py`.
3. **Train-Only Target Scaling, Protocol Audit & Dynamic Frozen Latent Caching (`dataset_utils.py`, `rve_to_lammps.py`)**:
   - `rve_to_lammps.audit_dataset_consistency` audits `dataset_master.csv` rows against `extract_atoms_and_bonds(..., stride=4)` and v2 `stress_strain.dat` headers to detect any stale pre-`f133458` dilated rows (`occ > 0`) prior to Phase 3 training.
   - After Phase 2 completes, all 2,000 RVEs are encoded once with the frozen `vqvae_best.pt` into cached quantized latents `vqvae_latents.pt` of shape `(2000, 64, 16, 16)` (with `latent_shape` metadata validated on reload). Phase 3A and Phase 3B dynamically read `(C, H, W)` from `vqvae_latents.pt` and flatten to `(C, H*W)` — i.e., `(64, 256)` — without hardcoding latent dimensions.
   - **Stress scaling (`StressScaler`, `mode = "signed_log1p"`, `log_scale = 100.0 MPa`)**: Because compressive peak stresses span two orders of magnitude across pure 0D ($\sim 10^3\text{ MPa}$) to quaternary 0D–3D ($\sim 10^5\text{ MPa}$), stresses are transformed via $u = \operatorname{sign}(\sigma)\,\ln(1 + |\sigma|/100)$ and min–max mapped to `[-1, 1]` using `u_min`, `u_max` fitted **strictly on the train split** — preserving high numerical resolution in the elastic regime $\varepsilon \in [0.00, 0.10]$ and matching `ElucidatedImagen`'s `[-1, 1]` dynamic thresholding.
   - **Latent scaling (`LatentScaler`)**: Quantized VQ-VAE latents are scaled by `z_scale = max(quantile(|z_train|, 0.999), 1.0)` (fitted strictly on train) into `[-1, 1]` before diffusion and unscaled prior to `vqvae.decode_snapped(z)`.
4. **Phase 3A & 3B Diffusion Training (`train_forward_diffusion.py`, `train_inverse_diffusion.py`)**:
   - Both models use the `HierarchicalDesign` 1D U-Net + Karras EDM (`ElucidatedImagen`, `timesteps = 96`, `dim = 128`) wrappers with `VAE = None` (operating on cached discrete latents), stale-checkpoint shape guards on resume, and a deepcopy-free `ModelEMA` (`beta = 0.995`) that caches parameter references prior to `ElucidatedImagen.get_unet()`'s `ModuleList` $\to$ `list` swap so all U-Net weights receive gradient clipping and EMA updates cleanly under PyTorch 2.x.
   - **Phase 3A Joint Conditioning, Physics-Auxiliary Loss & 5-Sample DDIM ODE Ensemble**: Conditions jointly on `(70, 258)` sequences (`dataset_utils.build_forward_cond_tensor`) combining the `(64, 256)` VQ-VAE latents, 6 explicit normalized phase descriptors `[\phi_{0\text{D}}, \phi_{1\text{D}}, \phi_{2\text{D}}, \phi_{3\text{D}}, \phi_{\text{total}}, \phi_{1\text{D}}+\phi_{2\text{D}}]` broadcast across all tokens, and 2 global channel-wise pooled (`mean`, `std`) latent summary tokens (with `OneD_Unet.max_text_len = 258`). Trains with Karras EDM denoising loss plus noise-reliability-weighted ($w(\sigma) = \sigma_{\text{data}}^2 / (\sigma^2 + \sigma_{\text{data}}^2)$) auxiliary losses on denoised $\hat{x}_0$ for the elastic regime ($\varepsilon \in [0.00, 0.12]$), differentiable Young's modulus $\hat{E}_c$, and differentiable toughness $\hat{U}_T$, and evaluates a **5-sample deterministic DDIM/EDM ODE ensemble mean** (`S_churn = 0.0`).
   - **Phase 3B Inverse Designer & Surrogate Screening**: Generates multi-candidate (`n_candidates = 4`) de novo 0D–3D RVEs via classifier-free guidance (`cond_scale = 1.5`) with micro-batched VQ-VAE decoding and channel-calibrated percolation-preserving 4-channel conversion, screens candidates with the upgraded joint Phase 3A DDIM ODE surrogate, and exports PNGs, 4-channel `.npy` arrays, and ready-to-run `data.rve`/`in.compress` inputs under `inverse_candidates/` for closed-loop LAMMPS verification.



