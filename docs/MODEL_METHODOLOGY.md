# Model Methodology

This document states what the computational model represents, its physical
assumptions, mathematical components, inputs, outputs and current limitations.
It describes the validated model version 1.0.0 (He I 10830 Å two-term M2-A
model with homogeneous-slab polarized radiative transfer).

---

## 1. What the model represents

The model calculates the steady-state quantum-state polarization of atomic
helium in the He I 10830 Å multiplet under an anisotropic, unpolarized
radiation field and a magnetic field, and synthesises the resulting Stokes
I/Q/U/V line profiles after radiative transfer through a homogeneous local
slab.

The physical system is the NIST two-term model **M2-A**:

- lower term `2^3S` with `J = 1` (3 magnetic sublevels);
- upper term `2^3P` with `J = 0, 1, 2` (1 + 3 + 5 = 9 magnetic sublevels);
- three electric-dipole fine-structure transitions
  `2^3S_1 → 2^3P_{0,1,2}` around 1083 nm.

The engine solves the coupled atomic density matrix, magnetic Hamiltonian,
Hanle/Zeeman physics, explicit collisional relaxation, polarized line
coefficients and slab transfer in a single consistent calculation.

### What it is not

It is not an exoplanet transit model, a 3-D atmosphere model, an escape or
outflow model, a stellar-disk spatial integration, a planetary line-of-sight
ray integration, a continuum/scattering model, an inhomogeneous multilayer
model, or a magnetic-field inversion. No planetary magnetic-field detection
or inference is implemented.

---

## 2. Atomic model and data

### 2.1 Levels and transitions

The packaged model is `data/he_i_10830_atomic_model.json`, generated from
NIST ASD quantities with documented provenance and quality flags. Raw NIST
ASD snapshots are not redistributed because NIST Standard Reference Data
terms require prior permission; the selected derived values are retained with
attribution (`THIRD_PARTY_NOTICES.md`). The packaged JSON is the runnable
reference artifact, and rebuilding directly from primary NIST/ExoData
snapshots is disabled in this showcase.

| Quantity | Value / status |
|---|---|
| Lower level `2^3S_1` | `J = 1`, `L = 0`, `S = 1`, even parity |
| Upper levels `2^3P_J` | `J = 0, 1, 2`, `L = 1`, `S = 1`, odd parity |
| Fine-structure vacuum wavelengths | 1083.205748, 1083.321676, 1083.330645 nm (Ritz) |
| Air wavelengths | Derived by Edlén conversion (~1082.909, 1083.025, 1083.034 nm) |
| `A_ul` | 1.0216×10⁷ s⁻¹ (common upper-term value from NIST) |
| `f_lu` | 0.059902, 0.17974, 0.29958 |
| Natural lifetime | 1/A_ul ≈ 9.7886×10⁻⁸ s |
| Natural FWHM | ≈ 1.6259 MHz |
| Landé g-factors (LS-derived) | lower `2.0`; upper `J=0: 0`, `J=1,2: 1.5` |

The Landé g-factors are **derived** from LS coupling (`g_L = 1`, `g_S = 2`),
not measured values; the model flags them as `DERIVED` and records the
missing measured values and uncertainties. Reduced dipoles and Einstein
B coefficients are derived from the NIST `A_ul` values using SI relations.

### 2.2 Documented missing data

Missing parameters remain explicitly `MISSING` rather than being replaced by
defaults. These include:

- measured He I `2^3S`/`2^3P` Landé g-factors and uncertainties;
- quantitative NIST `A_ul`/`f_lu` uncertainties;
- verified extended `3^3S/3^3P/3^3D` transition data;
- observed (non-Ritz) wavelengths;
- complete rank-resolved/upper/neutral collision depolarization, alignment
  transfer, `He(2^3S)+H` spin exchange, state-to-state electron impact rates,
  pressure broadening, photoionization, radiative recombination and cascade
  data.

---

## 3. Atomic system and magnetic Hamiltonian

For each level the model constructs magnetic basis states `|L S J M⟩`,
angular-momentum operators and normalized electric-dipole blocks consistent
with the shared lower level. The atomic Hamiltonian is diagonal in zero field
with the NIST fine-structure energies.

The magnetic interaction is included **exactly within each LS term** as

\[
H_B = \mu_B\, \mathbf{B}\cdot(\mathbf{L} + 2\mathbf{S})
= \mu_B B (L_z + 2S_z)
\]

in the frame with `z` along the magnetic field. Diagonalising
`H_atom + H_B` for each fixed total magnetic quantum number gives
field-dressed eigenvalues, eigenvectors and transformed dipole operators.
The same field-dressed eigenbasis is used for the statistical-equilibrium
solve, Hanle response and exact Zeeman components, so there is no double
counting of Hanle and Zeeman physics.

The weak-field linear Zeeman expression is retained only as a labelled
diagnostic with an explicit validity check (the He I `2^3P` Paschen–Back
scale is ≈ 818 G). At stronger fields only the exact field-dressed
components are normative.

**Inter-term/configuration mixing and hyperfine/³He structure are omitted**
in the two-term M2-A model.

---

## 4. Radiation field and irreducible tensors

The incident radiation is explicitly user-supplied, unpolarized and
characterised by a spectrum and geometry. Supported specifications are:

- uniform isotropic radiation;
- a collimated beam with direction, dilution or solid angle;
- a finite stellar disk with centre direction, angular radius, optional limb
  darkening (uniform, linear, quadratic or polynomial) and angular quadrature;
- a uniform hemisphere;
- a sum of directional components and isotropic backgrounds;
- precomputed irreducible tensor tables for matched benchmarks.

Spectra may be constant occupation, constant specific intensity, blackbody,
or tabulated intensity/occupation with explicit provenance. No hidden solar
radiation model is inserted.

From the radiation field the model computes the irreducible radiation tensor
moments `J^K_Q` (baseline ranks `K = 0, 2`) and the Cartesian coherency
tensor. These moments drive absorption, stimulated emission and radiative
pumping in the atomic equations. **Polarized radiation pumping (K = 1) is not
implemented**; all supplied radiation is unpolarized.

---

## 5. Density-matrix statistical equilibrium

### 5.1 State representation

The density matrix is represented in full Hermitian form:

- lower `J = 1` block: 3×3 (9 real parameters);
- upper `J = 0, 1, 2` block: 9×9 (81 real parameters);

for a total of **90 real unknowns**. Coherences between magnetic sublevels
and between fine-structure levels are retained according to their allowed
multipole ranks (lower `K ≤ 2`, upper `J = 2` up to `K = 4`). The trace is
normalised to one (closed two-term fractional populations).

### 5.2 Steady-state master equation

In steady state the density operator satisfies a linear equation containing:

1. **Coherent evolution** under `H_atom + H_B`:
   \(-\frac{i}{\hbar}[H, \rho]\).
2. **Radiative coupling:** second-order electric-dipole absorption and
   stimulated emission driven by the radiation tensor moments, plus
   spontaneous emission and radiative damping of coherences using the
   NIST-derived Einstein coefficients. Two coupling modes are available:
   - `flat_multiplet`: a shared radiation tensor and coherent `J–J′` coupling
     across the fine-structure multiplet;
   - `per_transition`: frequency-resolved secular coupling.
3. **Collisional superoperator:** optional, only from explicitly supplied
   collision models; the collision-free mode omits collisions and records the
   missing processes.

The equation is assembled as a real 90×90 linear system, with one redundant
equation replaced by the unit-trace constraint, and solved by dense LU
factorisation. The solver records and enforces diagnostics: condition number
limit, residual tolerance, rank, trace, Hermiticity, minimum eigenvalue and
positivity of density blocks. Ill-conditioned, singular or unphysical
solutions raise structured errors or warnings rather than being silently
accepted.

### 5.3 Atomic alignment and Hanle response

From the solved density matrix the model extracts orientation (`K = 1`) and
alignment (`K = 2, …`) tensor components and diagnostics. Hanle critical
fields and regime boundaries (zero-field, weak, intermediate, saturated) are
computed from the full solve and cross-checked against analytic single-
coherence formulas. Warnings are emitted where linear polarization alone has
known ambiguities:

- pure `K = 2` linear alignment is invariant under `B → −B`;
- there is a 90° Van Vleck-type orientation ambiguity;
- saturated linear-polarization magnitudes lose first-order sensitivity to
  field strength.

---

## 6. Collisions

Collisions are described by an explicit linear superoperator added to the
statistical-equilibrium equation. Supported process classes are rank-resolved
depolarization, level transfer and alignment transfer, each with rates in
s⁻¹ and declared quality/source metadata.

Policy:

- `collision_model = "none"` is the documented collision-free baseline; the
  omitted processes are listed in warnings and collision summaries.
- Explicit partial models require acknowledgement flags and scope notes.
- Missing required rates raise `MissingCollisionDataError`.
- Order-of-magnitude or sensitivity-assumed rates are labelled and are not
  treated as established helium data.

The acquired collision catalogue is sparse; complete helium collision rates
are a documented gap, and absolute metastable abundance is not determined by
the closed two-term model.

---

## 7. Spectral line profiles

Line profiles are frequency-normalized:

- **Complex Voigt:** `w(x + i a) / (√π Δν_D)`, where the real part gives the
  absorptive Voigt profile and the imaginary part gives the dispersive
  magneto-optical profile. `w` is the Faddeeva function
  (`scipy.special.wofz`).
- **Doppler:** purely real Gaussian-type profile mode.
- Doppler width `Δν_D = ν_rest v_D / c`; natural Lorentz half-width
  `(Γ_u + Γ_l)/(4π)` from field-dressed decay rates; optional extra Lorentz
  width defaults to zero; bulk velocity follows the receding-is-redshift
  convention with an optional relativistic Doppler switch.

---

## 8. Polarized line coefficients

In the field-dressed eigenbasis, the engine transforms the density matrices
and exact electric-dipole matrices derived from the NIST `A_ul` values into:

- absorption coefficients `η_I, η_Q, η_U, η_V`;
- emission coefficients `ε_I, ε_Q, ε_U, ε_V`;
- stimulated-emission contributions;
- magneto-optical coefficients `ρ_Q, ρ_U, ρ_V`.

The complex 2×2 response matrices are split into Hermitian real and imaginary
parts. The imaginary part maps to the propagation matrix with
`ρ_{Q,U,V} = −h_{Q,U,V}` (EQ-065 convention). Coherent emission/absorption
terms only support line-only opacity and emission; no continuum or other
species is included.

**Documented approximation:** for off-diagonal field-dressed coherence pairs,
the model uses the mean of the pair transition frequencies and the mean
upper-state decay rate (CRD-like treatment). This is recorded in diagnostics
and remains a known residual source relative to full multi-frequency partial
redistribution.

---

## 9. Radiative transfer and Stokes convention

### 9.1 Stokes convention

The Stokes vector is `[I, Q, U, V]` in the fixed EQ-063a convention:

- propagation direction `z = k` toward the observer;
- right-handed sky axes with `e_x × e_y = k`;
- `Q > 0` parallel to `e_x`;
- `U > 0` at +45°;
- `V > 0` for `E_y = −i E_x` under `exp(−iωt)`.

There is no ambiguous RCP/LCP label; the convention manifest is stored in
every result.

### 9.2 Propagation equation

The propagation matrix `K` has the EQ-065 structure: equal diagonal elements
in the Stokes basis, a symmetric `I ↔ polarization` block and an antisymmetric
off-diagonal block for magneto-optical terms. For a homogeneous slab the
transfer equation

\[
\frac{d\mathbf{S}}{ds} = -\mathbf{K}(s)\mathbf{S} + \mathbf{j}
\]

is solved **exactly** by the augmented 5×5 matrix exponential

\[
\mathbf{S}(L) = \exp\!\left(\begin{bmatrix}
-\mathbf{K} & \mathbf{j}\\
0 & 0
\end{bmatrix} L\right)
\begin{bmatrix}
\mathbf{S}(0)\\ 1
\end{bmatrix}
\]

where `L` is the slab length. If `optical_depth_tau` is supplied, the slab
length is derived from `L = τ / max_ν(η_net,I)`.

Output Stokes arrays are either physical SI specific intensity units
(`W m⁻² Hz⁻¹ sr⁻¹`, with coefficients in `m⁻¹` and emission in
`W m⁻³ Hz⁻¹ sr⁻¹`) or dimensionless relative to a constant positive boundary
`I`. Output normalization is explicit in every result.

---

## 10. Inputs and outputs

### 10.1 Required configuration inputs

| Key | Description |
|---|---|
| `atomic_model_file` | Optional path relative to `base_dir`; defaults to the packaged `data/he_i_10830_atomic_model.json`. |
| `radiation_field` | Explicit unpolarized radiation specification with spectrum and provenance. |
| `magnetic_field_T` | Finite 3-vector in `magnetic_field_frame` (default: radiation frame). |
| `wavelength_grid_nm` | Explicit `values`, or `start_nm`/`stop_nm`/`n_points`, plus `frame` (`vacuum` or `air`). |
| `line_of_sight_world` | Explicit non-zero line-of-sight 3-vector. |
| `line_profile` | Profile type and width (Doppler velocity or thermal), natural/extra Lorentz settings, bulk velocity. |
| `slab` | `number_density_m3` plus exactly one of `length_m` or `optical_depth_tau`. |
| `boundary_stokes` | `[I, Q, U, V]` boundary condition in EQ-063a convention. |
| `collisions` | `{"mode": "none"}` or explicit collision rate specification. |

Optional keys include `north_hint_world`, `magnetic_field_frame`,
`see_settings` (coupling mode, stimulated-emission switch, solver tolerances),
`output_normalization`, `provenance_extra` and `synthetic_fixture_note`.

### 10.2 Primary outputs

Every successful run produces:

- **Stokes arrays:** wavelength grid and `I, Q, U, V` arrays with units,
  normalization and convention manifest.
- **Validation:** standardised-output validation status and diagnostics.
- **Component summaries:** atomic model/registry status, magnetic
  Hamiltonian/Zeeman summary, radiation tensor summary, SEE solver
  diagnostics and traces, atomic alignment, Hanle diagnostics, collision
  summary, polarized-coefficient summary, transfer summary.
- **Provenance:** engine version/build date, configuration SHA-256, atomic
  model SHA-256 and source path, environment versions, `result_origin`,
  `is_observation = false`, `hazel_used = false`.
- **Warnings, missing parameters and limitations:** explicit, structured and
  quantified where applicable.
- **Persistence:** JSON result plus HDF5 Stokes arrays (optional through
  `output_dir`); deterministic fixed inputs give deterministic outputs.

### 10.3 Batch interface

`run_batch(manifest, output_dir=...)` reads a JSON manifest of jobs with
inline or file configurations and writes per-job outputs plus
`batch_result.json` containing job statuses, hashes, errors and missing
inputs. Incomplete jobs are reported as failed/missing, never fabricated.

---

## 11. Numerical safeguards

- Configuration preflight reports exact missing/invalid keys and affected
  calculations before execution.
- Finite/bounded input checks on fields, vectors, grids, densities, widths
  and boundary Stokes; boundary polarization inequality and emergent `I ≥ 0`.
- Density-matrix Hermiticity, trace normalization, rank, residual, condition
  number and positivity diagnostics.
- Propagation-matrix structural checks and matrix-exponential convergence
  diagnostics.
- Deterministic outputs with static build date; SHA-256 provenance hashes;
  bitwise HDF5 array round-trip.
- Explicit error classes for missing collision data, invalid units, singular
  steady state, ill-conditioned systems, unphysical solutions and
  unavailable backends.

---

## 12. Assumptions and current limitations

1. **Geometry:** homogeneous, time-independent single slab; no 3-D structure,
   stratification, transit/occultation geometry, covering fractions, escape,
   stellar-disk spatial integration or planetary ray integration.
2. **Atomic structure:** two-term M2-A LS coupling only; no inter-term or
   configuration mixing, no hyperfine structure or ³He.
3. **Magnetic physics:** exact within-term `H_B`; weak-field Zeeman valid
   only below ≈ 818 G and kept as a diagnostic; Hanle linear-polarization
   degeneracies (`B → −B`, 90° Van Vleck ambiguity, saturation) remain.
4. **Radiation:** unpolarized radiation only, K = 0, 2 tensor moments only;
   no K = 1 polarized pumping and no built-in solar radiation model.
5. **Atomic data:** LS Landé g-factors are derived, not measured; A/f
   uncertainties are qualitative/absent; extended `3^3` terms are not
   NIST-verified; no quantitative uncertainty propagation.
6. **Collisions:** explicit superoperator interface is valid, but the
   acquired rate catalogue is sparse and many processes are missing or only
   sensitivity-assumed; collision-enabled results are conditional on the
   supplied flags; absolute metastable abundance is not determined.
7. **Line formation:** line-only coefficients and opacity; no continuum,
   scattering phase matrix, line overlap, other species or
   frequency-coherent full PRD; off-diagonal coherence pairs use the
   documented mean-frequency/mean-upper-decay approximation.
8. **Validation scope:** software tests and implemented-scope physical
   checks verify internal consistency and benchmark agreement; they do not
   establish missing physics, real-atmosphere collisional rates or
   exoplanet-atmosphere validity. HAZEL's public five-term solar model is
   not physically equivalent, and no exoplanet observational validation
   exists.
9. **Inference:** no Bayesian posterior, MCMC, magnetic-field inversion or
   detection algorithm is implemented; synthetic recovery artifacts are
   forward-model sensitivity checks only.
10. **Performance:** single synthesis is CPU-bound and single-threaded; no GPU
    acceleration is implemented or claimed.
