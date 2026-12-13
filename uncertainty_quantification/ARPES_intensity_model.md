# ARPES intensity model for relaxed TBLG

Reference documentation for the ARPES intensity computed by

- `run_uq_propagation_bands.py --arpes-ky-path` — diagonalises the TB Hamiltonian
  on cut V and writes `evals` + `arpes_weights` $W^\lambda(p_z)$ (not full evecs)
- `visualizations/plot_arpes_tblg_band_gap.py` — reads those NPZs and forms $I(k,E)$
- `visualizations/plot_arpes_cutV_tblg.py` — standalone cut + comparison (inline)
- `visualizations/plot_arpes_cutV_vs_experiment.py` — extracts p1/p2 vs experiment

Experimental reference: Q. Li, H. Zhang *et al.*, "Evolution of the flat band and the role of
lattice relaxations in twisted bilayer graphene", *Nat. Mater.* **23**, 1070–1076 (2024),
DOI `10.1038/s41563-024-01858-4`. Their Eq. (1) is the target expression.

---

## 1. The expression being evaluated

### 1.1 Final form (as implemented)

$$
I(\mathbf{p}_\parallel, p_z, E)\;=\;\sum_{\lambda}
\underbrace{\left|\sum_{i=1}^{N} c^{\lambda}_{i}(\mathbf{k}_\parallel)\,
e^{-\mathrm{i}\,p_z z_i}\right|^{2}}_{\textstyle W^\lambda(p_z)\ \ \text{(matrix element)}}
\;\underbrace{\frac{1}{\sigma\sqrt{2\pi}}
\exp\!\left[-\frac{\bigl(E-\varepsilon_\lambda\bigr)^{2}}{2\sigma^{2}}\right]}
_{\textstyle \delta_\sigma(E-\varepsilon_\lambda)\ \ \text{(broadened }\delta\text{)}}
\qquad\text{with}\quad \mathbf{k}_\parallel=\mathbf{p}_\parallel .
$$

The Bloch Hamiltonian is diagonalised **at the probe momentum itself**
($\mathbf{k}_\parallel = \mathbf{p}_\parallel$, i.e. the first moiré Brillouin zone,
$\mathbf{G}=0$), which is why no in-plane phase appears. Section 1.3 derives this;
Section 5.2 explains why the in-plane phase must *not* be included.

### 1.2 The underlying tight-binding problem

Eigenvalues $\varepsilon_\lambda$ and coefficients $c^\lambda_i$ come from

$$
H(\mathbf{k})\,\mathbf{c}^{\lambda} = \varepsilon_\lambda\,\mathbf{c}^{\lambda},
\qquad
H_{ij}(\mathbf{k}) \;=\; \sum_{\mathbf{R}} t_{ij}(\mathbf{R})\,
\exp\!\bigl[\mathrm{i}\,\mathbf{k}\cdot(\mathbf{R}+\mathbf{r}_j-\mathbf{r}_i)\bigr],
$$

one $p_z$ orbital per carbon atom. The hoppings $t_{ij}$ are produced by the
Slater–Koster ACSF model `ACSF_hoppings_sk_M_9_W_6`:

$$
t_{ij} \;=\; \mathbf{d}_{ij}^{\mathsf{T}}\,\boldsymbol{\theta},
\qquad
\mathbf{d}_{ij} = \bigl[(1-n_{ij}^2)\,\mathbf{g}_{ij}\;\big|\;n_{ij}^2\,\mathbf{g}_{ij}\bigr],
$$

where $\mathbf{g}_{ij}$ is the ACSF radial descriptor of bond $ij$,
$n_{ij} = \hat{z}\cdot\hat{\mathbf{d}}_{ij}$ is the bond direction cosine (so the two
blocks carry the $pp\pi$ and $pp\sigma$ weights), and $\boldsymbol{\theta}$ is the
126-component hopping parameter vector drawn from the MCMC ensemble.

Because the neighbour list is built one-way (`bothways=False`), the code assembles the
upper triangle and symmetrises as `H = H + H.conj().T` — no factor of $\tfrac12$.

### 1.3 Why only the out-of-plane phase survives

For a plane-wave final state $e^{\mathrm{i}\mathbf{p}\cdot\mathbf{r}}$ the photoemission
amplitude from the Bloch state $\psi_{\mathbf{k}\lambda}$ is

$$
A_\lambda(\mathbf{p}) \;\propto\;
\sum_i c^\lambda_i \sum_{\mathbf{R}}
e^{\mathrm{i}\mathbf{k}\cdot(\mathbf{R}+\mathbf{r}_i)}
e^{-\mathrm{i}\mathbf{p}\cdot(\mathbf{R}+\mathbf{r}_i)}
\;=\;
\sum_i c^\lambda_i\,
e^{\mathrm{i}(\mathbf{k}-\mathbf{p})\cdot\mathbf{r}_i}
\underbrace{\sum_{\mathbf{R}} e^{\mathrm{i}(\mathbf{k}-\mathbf{p})\cdot\mathbf{R}}}
_{\propto\;\delta_{\mathbf{p}_\parallel,\,\mathbf{k}_\parallel+\mathbf{G}}} .
$$

The lattice sum is 2D-periodic, so it constrains only the **in-plane** momentum:
$\mathbf{p}_\parallel = \mathbf{k}_\parallel + \mathbf{G}$, with $\mathbf{G}$ a *moiré*
reciprocal lattice vector. $p_z$ is unconstrained. Evaluating on that shell,

$$
A_\lambda(\mathbf{p}) \;\propto\;
\sum_i c^\lambda_i\,
e^{-\mathrm{i}\mathbf{G}\cdot\mathbf{r}_{i\parallel}}\,
e^{-\mathrm{i} p_z z_i},
\qquad \mathbf{G} = \mathbf{p}_\parallel-\mathbf{k}_\parallel .
$$

Setting $\mathbf{k}_\parallel=\mathbf{p}_\parallel$ gives $\mathbf{G}=0$ and the in-plane
factor becomes unity, leaving Eq. (1.1). This is not an approximation — it is a
consequence of the **atomic gauge** used in §1.2, verified numerically in
`visualizations/_diag_gauge_check.py`:

```
||H(k+G) - H(k)||_max         = 5.347e-01    (would be 0 in the lattice gauge)
||H(k+G) - U^dag H(k) U||_max = 4.933e-15    (0 => atomic gauge, U = diag(e^{i G.r_i}))
```

In the atomic gauge the eigenvectors at $\mathbf{k}+\mathbf{G}$ satisfy
$c_i(\mathbf{k}+\mathbf{G}) = e^{-\mathrm{i}\mathbf{G}\cdot\mathbf{r}_i}c_i(\mathbf{k})$,
so choosing $\mathbf{k}_\parallel = \mathbf{p}_\parallel$ automatically selects the
correct plane-wave component.

### 1.4 Relation to Eq. (1) of the paper

The paper writes

$$
I(\mathbf{p},E)\;\propto\;\sum_{\mathbf{k},\lambda}
\Bigl|\sum_{l} B_l \sum_{\alpha} A_\alpha \sum_{\mathbf{G}}
\delta_{\mathbf{p}_\parallel,\mathbf{k}+\mathbf{G}}\,
\Psi_{\mathbf{G},l,\alpha;\lambda}(\mathbf{k})\Bigr|^{2}
\delta(E-\epsilon_{\mathbf{k},\lambda}),
$$

with $B_l = e^{\mathrm{i}k_\perp l \hat{c}z}$ the layer-interference factor and
$A_\alpha = e^{\pm\mathrm{i}\varphi}$ the sublattice factor set by the in-plane light
polarisation. The correspondence with Eq. (1.1) is:

| Paper | Here | Note |
|---|---|---|
| $\Psi_{\mathbf{G},l,\alpha;\lambda}$ | $c^\lambda_i$ | atomistic; the layer/sublattice/$\mathbf{G}$ indices are all folded into the site index $i$ |
| $B_l = e^{\mathrm{i}k_\perp l c}$ | $e^{-\mathrm{i}p_z z_i}$ | continuous in $z_i$, so it also captures corrugation rather than assuming two flat layers |
| $A_\alpha = e^{\pm\mathrm{i}\varphi}$ | **not implemented** (set to 1) | see §6 |
| $\delta(E-\epsilon)$ | $\delta_\sigma(E-\varepsilon_\lambda)$ | Gaussian of width $\sigma$ |
| BM continuum model | atomistic TB on the relaxed supercell | no $\omega_{AB}$, $\alpha$, $\lambda$ fit parameters |

Because the atomistic $c^\lambda_i$ carry the layer index implicitly through $z_i$, the
single factor $e^{-\mathrm{i}p_z z_i}$ reproduces $B_l$ exactly in the limit of two flat
layers and generalises it when the layers buckle.

---

## 2. Variable definitions

### 2.1 Physical quantities

| Symbol | Code | Units | Definition |
|---|---|---|---|
| $\mathbf{p}_\parallel$ | `k_par`, `kvec[ik]` | Å⁻¹ | In-plane photoelectron momentum. Equals the crystal momentum used in $H$. |
| $p_z$ | `--kz`, `p_z`, `DEFAULT_ARPES_PZ` | Å⁻¹ | Out-of-plane photoelectron momentum $k_\perp$; fixed by photon energy, **not** a crystal momentum. |
| $E$ | `e_grid` | eV | Binding energy relative to $E_F$ ($E<0$ = occupied). |
| $\lambda$ | band index | — | Eigenstate of $H(\mathbf{k})$ inside the retained energy window. |
| $\varepsilon_\lambda$ | `evals` | eV | Eigenvalue, already shifted by $-E_F$. |
| $c^\lambda_i$ | `v[:, lambda]` | — | TB coefficient on site $i$; columns orthonormal, $\sum_i|c^\lambda_i|^2=1$. |
| $\mathbf{r}_i=(x_i,y_i,z_i)$ | `pos[i]` | Å | Cartesian position of atom $i$ in the relaxed supercell. |
| $N$ | `N` | — | Atoms in the supercell (**1588** at θ=2.88°). |
| $\sigma$ | `--broadening` | eV | Gaussian standard deviation replacing $\delta(E-\varepsilon)$. |
| $t_{ij}$ | `hoppings` | eV | Hopping for bond $ij$. |
| $\mathbf{R}$ | in `pair_v` | Å | Lattice translation; `pair_v` $=\mathbf{R}+\mathbf{r}_j-\mathbf{r}_i$. |
| $\boldsymbol{\theta}$ | `params` | — | 126-component hopping parameter vector (ensemble mean). |
| $E_F$ | `fermi_level` | eV | Fermi level, §3.3. |
| $W^\lambda$ | `w_kz[j]` | — | Per-band matrix-element weight $\bigl|\sum_i c^\lambda_i e^{-\mathrm{i}p_z z_i}\bigr|^2$. |

### 2.2 Geometry of the relaxed θ=2.88° supercell

Measured from the mean relaxed structure (`_diag_dirac_location.py`,
`_diag_fold_check.py`):

| Symbol | Code | Value | Definition |
|---|---|---|---|
| $a$ | `a_real` | 2.46940 Å | Graphene lattice constant, from $|\mathbf{a}_1^{\text{super}}|/\sqrt{397}$ for the $(m,n)=(11,12)$ cell |
| $\lvert\mathbf{K}\rvert$ | `K_mag` | 1.69628 Å⁻¹ | $4\pi/3a$ |
| $k_\theta$ | `dk_theta` | 0.08526 Å⁻¹ | $2\lvert\mathbf{K}\rvert\sin(\theta/2)$ = Dirac-point separation $\lvert\mathbf{K}_t-\mathbf{K}_b\rvert$ |
| $c$ | `c_interlayer` | 3.4698 Å | Mean interlayer spacing, $\langle z\rangle_{\text{top}}-\langle z\rangle_{\text{bot}}$ |
| $\kappa$ | `kappa` | Å⁻¹ | $\sqrt{(k_\theta/2)^2+(k_y-\lvert\mathbf{K}\rvert)^2}$ — distance from either Dirac cone on the $k_x=0$ bisector |

$\kappa$ is the abscissa used for model↔experiment comparison because it removes both
the twist-angle difference (2.88° vs 2.60°) and the lattice-constant difference
(2.4694 Å vs 2.46 Å) between the calculation and the measurement.

---

## 3. Default parameters and why

### 3.1 `--kz 5.0` Å⁻¹ — out-of-plane photon momentum

**This is the single most important non-obvious default.** The measurements used
$h\nu = 95$ and $100$ eV, which the paper's Methods state correspond to
$k_z = 5.0$ and $5.1$ Å⁻¹. We take 5.0 Å⁻¹.

It matters because $p_z$ sets the interference phase between the two layers. With
$c=3.4698$ Å,

$$
p_z c = 5.0 \times 3.4698 = 17.35\ \text{rad} \equiv 274^\circ \pmod{360^\circ},
$$

a large relative phase. Writing the amplitude in terms of per-layer sums
$S_{b},S_{t}$ (exact for flat layers):

$$
A_\lambda \simeq e^{-\mathrm{i}p_z z_b}\bigl(S_b + e^{-\mathrm{i}p_z c} S_t\bigr).
$$

- At $p_z=0$ the layers add strictly in phase, so only the layer-**symmetric**
  combination has weight and the antisymmetric remote band (**p1**) is completely
  extinguished. This is visible in panel (b) of
  `arpes_cutV_kx0_ky1.5-1.7_matrix_element_comparison.png`: a single band instead of two.
- At $p_z=5.0$ Å⁻¹ both p1 and p2 appear, with p2 brighter (model median
  $I(p_2)/I(p_1)=1.21$), matching the experimental weight ordering at θ=2.60°.

The paper identifies this factor as "the dominant factor leading to the spectral weight
transfer". Note that $p_z$ affects **only** matrix elements, never eigenvalues — the
extracted $\Delta E(p_1,p_2)$ is identical for all $p_z$ (verified: 361 meV at
$p_z=2.5, 5.0, 7.5$ Å⁻¹).

*Sign convention:* $e^{-\mathrm{i}p_z z}$ vs $e^{+\mathrm{i}p_z z}$ is a complex
conjugation, equivalent to swapping valleys. It does not change $|A|^2$ for this
symmetric cut; the minus sign is kept because it follows from the derivation in §1.3.

`--kz-scan 0.0 2.5 5.0 7.5` computes the same bands at several $p_z$ for the
sensitivity panel. This is the atomistic analogue of the paper's Fig. 5a–c, where they
vary the interlayer spacing $c$ at fixed $k_\perp$ — only the product $p_z c$ enters.

### 3.2 `--ky-min 1.5 --ky-max 1.7`, `kx = 0` — the "cut V" path

This reproduces the paper's *cut V*, which is the cut that resolves p1 and p2.

In the relaxed $(m,n)=(11,12)$ supercell the moiré vector $\mathbf{a}_1^{\text{super}}$
lies along $+x$. That rotates the two graphene layers to $-31.437^\circ$ and
$-28.563^\circ$, placing their Dirac points at

```
layer 1 K :  28.563°,  88.563°, 148.563°, ...
layer 2 K :  31.437°,  91.437°, 151.437°, ...
```

so $\mathbf{K}_t$ and $\mathbf{K}_b$ are bisected by the $+k_y$ axis. On $k_x=0$ the two
cones are exactly degenerate, and interlayer hybridisation splits them into p1/p2 —
precisely the configuration sketched in the paper's Fig. 3l. The window
$k_y\in[1.5,1.7]$ brackets $\lvert\mathbf{K}\rvert=1.696$ Å⁻¹ and covers the
experimental data range (1.509–1.687 Å⁻¹).

> **Do not centre this cut on mid($\mathbf{K}$, $\mathbf{K}'$) of the ideal unrotated
> graphene frame.** For this supercell
> $\tfrac12(\mathbf{K}+\mathbf{K}') = 10\,\mathbf{b}_1^m + 10\,\mathbf{b}_2^m$ to within
> $5\times10^{-4}$ of a reciprocal lattice unit (the residual is only because
> mid($\mathbf{K},\mathbf{K}'$) is built with $a=2.46$ Å while the cell has
> $a=2.4694$ Å). It therefore folds onto **moiré Γ**, not a Dirac point: the
> eigenvalues there are the Γ eigenvalues. Cuts centred on it probe Γ, give vanishing
> intensity, and yield a meaningless "gap". See the warning on
> `run_uq_propagation_bands._arpes_perp_KK_path_cart` and `_diag_fold_check.py`.

### 3.3 `E_F` — Fermi level from half filling at Γ

$E_F = \tfrac12\bigl(\varepsilon_{N/2-1}+\varepsilon_{N/2}\bigr)$ evaluated at
$\mathbf{k}=0$, giving **−0.4150 eV** for the mean structure.

One $p_z$ orbital per atom at charge neutrality means exactly $N/2$ occupied bands, so
the midgap level is well defined. It is evaluated at Γ rather than on the cut because
the particle number is $k$-independent while a windowed diagonalisation on the cut does
not return the full spectrum. Γ requires one full $1588\times1588$ `eigh`; every cut
point then uses the cheap windowed solver.

Sanity check: with this $E_F$ the Dirac points $\mathbf{K}_t,\mathbf{K}_b$ sit at
$\pm0.014$ eV, i.e. essentially at $E_F$, as expected for undoped TBLG.

### 3.4 `--broadening 0.05` eV

Matches the stated experimental energy resolution of **50 meV** (Methods: "overall
energy and angular resolution were set to 50 meV and 0.1°"). $\sigma$ is a standard
deviation, and the Gaussian is normalised so the spectral weight $\sum_\lambda W^\lambda$
is conserved as $\sigma$ changes.

`plot_arpes_tblg_band_gap.py` keeps `DEFAULT_BROADENING = 0.025` eV because that script
locates peak *positions* for gap extraction, where less smearing reduces bias between
nearby peaks.

### 3.5 `--n-ky 41`

Gives $\Delta k_y = 0.005$ Å⁻¹ over $[1.5, 1.7]$. The experimental momentum resolution
is $\Delta k \approx k_{\text{tot}}\,\Delta\theta \approx 4.9\ \text{Å}^{-1}\times
(0.1^\circ\ \text{in rad}) \approx 0.0085$ Å⁻¹, so the grid is about twice as fine as the
measurement and does not limit the comparison. Cost is 41 windowed diagonalisations
(~1 min wall time).

### 3.6 `--e-lo -1.70 --e-hi 0.40` eV — retained energy window

`scipy.linalg.eigh(..., subset_by_value=(E_F + e_lo, E_F + e_hi))` keeps only the ~76–78
eigenpairs in this range instead of all 1588. The window covers the full experimental
range (p1 reaches −1.18 eV) with margin for the Gaussian tails, and extends above $E_F$
so the unoccupied branch is visible for context. This is what makes the calculation
tractable: a full $1588\times1588$ diagonalisation costs ~100 s per $k$-point, the
windowed solver a few seconds.

### 3.7 `RCUT = 6.0` Å — hopping cutoff

Not a free choice: it must equal the cutoff used to build the ACSF descriptors that the
`ACSF_hoppings_sk_M_9_W_6` ensemble was trained with. Geometrically it is ample —
interlayer neighbours at $\Delta z=3.47$ Å are included out to an in-plane offset of
$\sqrt{6^2-3.47^2}=4.9$ Å.

### 3.8 Structure and parameters: ensemble means

- **Structure** — MIC average of the last frame of all **500** relaxation trajectories
  for `POD_energy_POD_index_15_8bb97b2162397248` at $T=0.1$, θ=2.88°
  (`run_uq_propagation_bands._mean_relaxed_structure`). Cached as
  `bands/arpes_band_gap/mean_relaxed_theta2.88.xyz` so repeat runs skip the 18 s average.
- **TB parameters** — mean over the **10017** hopping ensemble samples.
- **TB ensemble temperature $T=0.25$** — selected automatically as the temperature
  minimising `miscalibration_area` in
  `calibration_metrics/calibration_ACSF_hoppings_sk_M_9_W_6_mcmc_hopping.npz`, the same
  rule the rest of the UQ workflow uses.

These are point estimates, appropriate for a deterministic model↔experiment comparison.
Propagating the ensemble would give error bars on $\Delta E(p_1,p_2)$ but requires
$N_{\text{samples}}\times41$ diagonalisations.

### 3.9 `--ky-edc 1.61` Å⁻¹

The paper extracts $\Delta E(p_1,p_2)$ at $k_y=1.61$ Å⁻¹ (Fig. 3r) and explicitly warns
that "$\Delta E$ depends on the choice of $k_y$ … therefore $k_y$ needs to be fixed when
comparing experimental results and calculated results". We use the same value.

---

## 4. Normalisation and units

$I$ is in arbitrary units. Absolute scale is meaningless here because the atomic form
factor, the polarisation prefactor, and the photon flux are all dropped, so every image
and EDC is normalised to its own maximum. Only *relative* quantities are compared:

- peak **positions** → $\Delta E(p_1,p_2)$, band dispersions
- peak **height ratio** → $I(p_2)/I(p_1)$ spectral weight transfer

---

## 4b. What is written to the NPZ (`--arpes-ky-path`)

Full eigenvectors are **not** saved (too large for ensemble UQ).  Each
`sampleNNNN.npz` stores:

| Key | Shape | Meaning |
|---|---|---|
| `evals` | `(n_k, n_b)` | $\varepsilon_\lambda - E_F$ (eV); NaN-padded |
| `arpes_weights` | `(n_k, n_b)` | $W^\lambda(p_z)=\bigl\|\sum_i c_i^\lambda e^{-\mathrm{i}p_z z_i}\bigr\|^2$ |
| `arpes_pz` | scalar | $p_z$ used when forming the weights (default 5.0 Å⁻¹) |
| `n_bands_per_k` | `(n_k,)` | number of finite bands at each $k$ |
| `kvec`, `k_dist`, … | — | cut V geometry (`kx=0`, `ky` span) |
| `positions`, `cell` | — | geometry (diagnostic / legacy); **not** required for plotting |

Plotting (`plot_arpes_tblg_band_gap.py`) then evaluates

$$
I(k,E)=\sum_\lambda W^\lambda(p_z)\,\delta_\sigma(E-\varepsilon_\lambda)
$$

directly from `evals` + `arpes_weights`.  Change $p_z$ by re-running
`run_uq_propagation_bands.py --arpes-ky-path --arpes-pz …` (weights are baked in).

---

## 5. Two constructions that are *not* used, and why

### 5.1 $p_z = 0$

Retained only as a diagnostic (`--kz-scan 0.0`). As shown in §3.1 it silences p1
entirely, which is what made the earlier calculations show a single band.

### 5.2 Legacy in-plane phase $\bigl|\sum_i c_i e^{+\mathrm{i}\mathbf{p}_\parallel\cdot\mathbf{r}_i}\bigr|^2$

Computed as `w_old` for comparison. In the atomic gauge this expression implicitly sets
$\mathbf{G}=-\mathbf{k}_\parallel$, which is **not** a moiré reciprocal lattice vector,
so it does not correspond to any plane-wave component of the state. It mixes many
$\mathbf{G}$ components incoherently and produces speckle instead of bands — panel (a)
of `arpes_cutV_kx0_ky1.5-1.7_matrix_element_comparison.png`. It would be the correct
in-plane factor only in the *lattice* gauge
$H_{ij}(\mathbf{k})=\sum_\mathbf{R}t_{ij}(\mathbf{R})e^{\mathrm{i}\mathbf{k}\cdot\mathbf{R}}$,
which is not what this workflow builds.

---

## 6. Known omissions

| Omitted term | Consequence |
|---|---|
| Sublattice polarisation $A_\alpha=e^{\pm\mathrm{i}\varphi}$ | Modulates the A/B interference. Needed for quantitative constant-energy (Fermi-surface) maps; the paper identifies $B_l$, which *is* included, as dominant for the p1/p2 weight along cut V. |
| Carbon $2p_z$ atomic form factor $\tilde\phi(\mathbf{p})$ | Smooth envelope in $\mathbf{p}$; cancels in ratios at fixed $\mathbf{p}$. |
| Free-electron final-state $\lvert\mathbf{k}+\mathbf{G}\rvert$ matching | We assume a direct transition with $\mathbf{G}=0$ in the first moiré BZ. |
| Photoelectron inelastic mean free path / layer attenuation | Would weight the top layer slightly more than the bottom. |
| Lifetime broadening (Lorentzian) | Only Gaussian instrumental broadening is applied. |
| Many-body velocity renormalisation | Single-particle TB cannot reproduce the ARPES-enhanced $v_F$; see §7. |

---

## 7. Validation status

With the corrected matrix element and path, the model reproduces the qualitative
structure — two remote bands, p2 brighter than p1, correct dispersion shape. Residual
quantitative disagreement traces to the TB hopping amplitudes, not to the intensity
model:

| Quantity | Model | Experiment / accepted |
|---|---|---|
| $\Delta E(p_1,p_2)$ at $k_y=1.61$ Å⁻¹ | 361 meV | ~500 meV (495 meV interpolated) |
| $\hbar v_F$, monolayer | 5.42 eV·Å | 6.1–6.6 (DFT), 6.6–7.4 (ARPES) |
| $\gamma_1$, Bernal bilayer | 0.31 eV | 0.38–0.40 |
| $I(p_2)/I(p_1)$ | 1.21 (median) | >1 at θ=2.60° ✓ |

The hoppings are uniformly ~20–25% too weak. Multiplying all model energies by a single
factor **1.29** brings p1 and p2 onto the experimental points
(`arpes_cutV_kx0_ky1.5-1.7_vs_experiment.png`, panel d). Roughly half of that factor is
a genuine model shortfall (5.42 vs ~6.4 eV·Å from DFT) and half is the many-body ARPES
velocity enhancement, which no single-particle model can capture.

Reproduce these benchmarks with `visualizations/_diag_tb_energy_scale.py`.

---

## 8. Reproducing

```bash
cd uncertainty_quantification

# dispersion image + kz scan  (~2 min, 7 workers)
conda run --no-capture-output -n blg_uq \
    python visualizations/plot_arpes_cutV_tblg.py

# p1/p2 extraction and experimental comparison  (instant, reads the cached NPZ)
conda run --no-capture-output -n blg_uq \
    python visualizations/plot_arpes_cutV_vs_experiment.py
```

Diagnostics behind the choices documented above:

| Script | Question it answers |
|---|---|
| `visualizations/_diag_dirac_location.py` | Where are the true Dirac points of the relaxed structure? |
| `visualizations/_diag_fold_check.py` | Which probe momenta fold onto moiré Γ vs a BZ corner? |
| `visualizations/_diag_gauge_check.py` | Atomic or lattice gauge? (fixes the matrix element) |
| `visualizations/_diag_tb_energy_scale.py` | Model $\hbar v_F$ and $\gamma_1$ vs accepted graphene values |

Outputs are written to

```
bands/arpes_band_gap/POD_energy_POD_index_15_8bb97b2162397248/T0.1/
    ACSF_hoppings_sk_M_9_W_6_tbT0.25/theta2.88deg/
        arpes_cutV_kx0_ky1.5-1.7.npz
        arpes_cutV_kx0_ky1.5-1.7_matrix_element_comparison.png
        arpes_cutV_kx0_ky1.5-1.7_kz_scan_and_EDC.png
        arpes_cutV_kx0_ky1.5-1.7_vs_experiment.png
        arpes_cutV_kx0_ky1.5-1.7_dispersion_fit.npz
```
