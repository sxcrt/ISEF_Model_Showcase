# Model Architecture

**Model:** He I 10830 Å atomic-polarization and homogeneous-slab polarized
radiative-transfer forward model  
**Version:** 1.0.0  
**Package:** `atomic_physics_engine` (`src/atomic_physics_engine/`)

This document explains how the model is organised, which modules implement
each physical stage, and how data flows from an input configuration to a
standardised Stokes result. Mathematical details are in
[`MODEL_METHODOLOGY.md`](MODEL_METHODOLOGY.md).

---

## 1. High-level architecture

The model is a staged forward pipeline with explicit dataclasses and
JSON-compatible configuration. Each stage is independently importable and is
connected by the public workflow entry points:

```python
run_engine(config, base_dir=...)      # one complete calculation
run_batch(manifest, output_dir=...)   # file-based batch of calculations
run_batch_file(manifest_path, ...)    # batch from JSON manifest
```

No stage silently substitutes missing inputs. Preflight validation reports
missing or invalid keys together with the calculations they affect, and
`run_engine` refuses to fabricate a result when required inputs are absent.

```
Configuration (JSON-compatible dict)
        │
        ▼
[1] Preflight validation ................ engine_workflow.check_engine_configuration
        │
        ▼
[2] Atomic model loading ................ he_i.load_model / HeIModel
        │                                 registry.py, quantities.py, provenance.py
        ▼
[3] Atomic system construction .......... atomic_system.HeIAtomicSystem
        │                                 angular_momentum.py, constants.py, units.py
        ▼
[4] Radiation-field build & tensors ..... radiation_field.RadiationField
        │                                 coordinates.py
        ▼
[5] Collision-model construction ........ collisions.CollisionModel
        │                                 engine_workflow.build_collision_model
        ▼
[6] Single magnetic solve ............... magnetic_interactions.calculate_magnetic_interaction
        │   ├─ field-dressed Hamiltonian / Zeeman ... zeeman.py
        │   ├─ 90-real-unknown Hermitian SEE ........ statistical_equilibrium.py,
        │   │                                         density_matrix.py
        │   └─ Hanle diagnostics .................... hanle.py, atomic_alignment.py
        ▼
[7] Polarized line coefficients ......... polarized_lines.compute_polarized_line_coefficients
        │                                 line_profiles.py
        ▼
[8] Propagation matrix + slab transfer ... radiative_transfer.py
        │                                 (EQ-065, EQ-066a)
        ▼
[9] Standardised result ................. stokes_synthesis.py, output.py
        │                                 SynthesisResult (JSON/HDF5)
        ▼
[10] Integrated result & provenance ...... engine_workflow.EngineRunResult
                                            diagnostics, warnings, limitations, hashes
```

The same magnetic solution from stage 6 is reused by stage 7 (the synthesis
records `precomputed_magnetic_result_reused = true`). The magnetic field
enters the Hamiltonian once per fixed magnetic quantum number; Hanle and
Zeeman diagnostics are not solved as separate, potentially inconsistent
models.

An optional, independent HAZEL 2.0 adapter (`backends/`) sits outside the
science path and is never required for a calculation (`hazel_used = false` in
all results produced by this engine). It is retained for reference-benchmark
comparison and requires a separate external HAZEL installation.

---

## 2. Module map

### Atomic data and infrastructure

| Module | Responsibility |
|---|---|
| `provenance.py` | Read-only allowlisted access to reference files with SHA-256 verification and recorded provenance; prefers the bundled `reference_data/ExoData/` subset in this showcase. Raw NIST snapshots are excluded from the allowlist. |
| `quantities.py` | Quantity records with quality statuses (`VERIFIED`, `DERIVED`, `APPROXIMATED`, `MISSING`) and validation reports. |
| `registry.py` | Atomic-data registry validation (schemas, units, conflicts, selection rules) and magnetic-component construction. |
| `readers.py` | Readers/parsers for derived tables, collision catalogue and HAZEL reference files, plus optional NIST/external-database parser utilities (no raw NIST snapshots bundled). |
| `model_builder.py` | Reference builder used to generate the packaged model JSON from primary inputs. In this showcase its constructor raises `ProvenanceError` because raw NIST/ExoData snapshots are not redistributed; load the packaged model instead. |
| `he_i.py` | `HeIModel` interface: levels, transitions, derived quantities, missing parameters, completeness validation, JSON export/load. |
| `atomic_system.py` | Constructs the LS-coupled He I atomic system: magnetic sublevels, exact within-term `H_atom + H_B`, normalized electric dipoles, Landé g-factors. |
| `constants.py`, `units.py` | CODATA physical constants and unit conversions (energy, wavelength vacuum/air, Einstein A↔f, tesla↔gauss). |

### Radiation, geometry and angular momentum

| Module | Responsibility |
|---|---|
| `angular_momentum.py` | Wigner 3j/6j, Clebsch–Gordan coefficients, angular-momentum operators, spin rotation matrices. |
| `coordinates.py` | Reference frames, spherical/Cartesian conversions, tensor and Stokes-basis rotations, angular tensor functions. |
| `radiation_field.py` | Radiation spectra, limb darkening, directional/disk/hemisphere quadrature, irreducible tensor moments `J^K_Q` (K = 0, 2), Cartesian coherency, precomputed tensor tables. |

### Atomic state, magnetism and collisions

| Module | Responsibility |
|---|---|
| `density_matrix.py` | Hermitian block packing/unpacking, irreducible tensor decomposition, positivity and Hermiticity diagnostics. |
| `statistical_equilibrium.py` | Builds and solves the 90-real-unknown Hermitian statistical-equilibrium system (LU, trace normalization, condition/residual/positivity checks). |
| `atomic_alignment.py` | Extracts orientation/alignment tensors, `O20` comparisons, radiation-anisotropy summaries and reference diagnostics. |
| `hanle.py` | Hanle regime classification, critical fields, effective relaxation diagnostics and full-SEE Hanle response. |
| `zeeman.py` | Exact field-dressed within-term Zeeman components, selection rules, weak-field diagnostic and validity checks. |
| `magnetic_interactions.py` | Combined Hanle + Zeeman magnetic-interaction API; one field enters the SEE and field-dressed eigenbasis. |
| `magnetic_sensitivity.py` | Field-strength and orientation sensitivity scans. |
| `collisions.py` | Collision rate types, explicit collision superoperator, missing-rate policy, quality flags, acquired sparse catalogue loader. |
| `collision_sensitivity.py` | Controlled collision-rate and electron-density sensitivity scans. |

### Polarized synthesis and output

| Module | Responsibility |
|---|---|
| `line_profiles.py` | Frequency-normalized complex Voigt (Faddeeva `wofz`) and Doppler profiles, natural/extra Lorentz widths, bulk velocity. |
| `polarized_lines.py` | Field-dressed polarized emission, absorption, stimulated-emission and magneto-optical coefficients from density matrices and SI dipoles. |
| `radiative_transfer.py` | EQ-065 propagation matrix, structure checks, sky-basis rotations and exact homogeneous-slab transfer (EQ-066a augmented 5×5 matrix exponential). |
| `stokes_synthesis.py` | Direct synthesis interface `synthesize_polarized_spectrum`, slab geometry, wavelength-grid validation and single-solve reuse. |
| `output.py` | Standardised `SynthesisResult`, Stokes convention metadata, validation and deterministic JSON/HDF5 persistence. |

### Workflow, errors and optional reference backend

| Module | Responsibility |
|---|---|
| `engine_workflow.py` | Preflight `check_engine_configuration`, builders `build_radiation_field`/`build_collision_model`, `run_engine`, `run_batch`, `run_batch_file`, `EngineRunResult`, environment metadata. |
| `errors.py` | Structured exception hierarchy (`ValidationError`, `MissingCollisionDataError`, `ProvenanceError`, etc.). |
| `hazel.py` | Parsers and consistency checks for the pristine HAZEL reference atom/source files. |
| `backends/base.py` | Backend-independent request/result dataclasses and standardised `SynthesisResult` contract. |
| `backends/hazel2.py`, `backends/hazel2_runner.py` | Optional read-only HAZEL 2.0 WSL adapter and JSON bridge used only by the external benchmark tooling. |

---

## 3. Data flow and key interfaces

### 3.1 Configuration preflight

`check_engine_configuration(config)` validates the configuration before any
physics is executed. It returns a dictionary with completeness status,
missing required inputs, invalid inputs and the affected calculations. Required
sections are radiation field, magnetic field, wavelength grid, line of sight,
line profile, slab parameters, boundary Stokes vector and collision mode.

### 3.2 Atomic model

`load_model(path)` returns a `HeIModel` from the packaged
`data/he_i_10830_atomic_model.json`; this is the required path in this
showcase because rebuilding from primary NIST/ExoData snapshots is disabled
(`ProvenanceError`). The model contains four levels
(`2^3S_1` lower, `2^3P_{0,1,2}` upper), three fine-structure E1 transitions,
derived radiative quantities, documented missing parameters, provenance
records and validation metadata. `HeIAtomicSystem.from_he_i_model(model)`
constructs basis states, angular-momentum operators, LS Landé g-factors,
within-term magnetic Hamiltonian blocks and normalized dipoles.

### 3.3 Radiation field

`build_radiation_field(cfg)` accepts explicitly specified unpolarized
radiation:

- `uniform_isotropic`
- `collimated_beam` (direction, dilution or solid angle, spectrum)
- `stellar_disk` (centre direction, angular radius, optional limb darkening,
  angular quadrature)
- `uniform_hemisphere`
- `from_components` (directional components plus isotropic backgrounds)
- `precomputed_tensors` (frequency table plus explicit `J^K_Q` arrays, used for
  matched benchmark inputs)

Spectrum types are `constant_occupation`, `constant_intensity`, `blackbody`,
`tabulated_intensity` and `tabulated_occupation`. Every spectrum carries
provenance; there is no hidden solar radiation default. `RadiationField`
evaluates tensor moments at a requested reference frequency.

### 3.4 Collisions

`build_collision_model(cfg)` returns either:

- `{"mode": "none"}`: collision-free baseline; omitted processes are flagged
  in warnings and the collision summary; or
- `{"mode": "explicit_rates", ...}`: explicit depolarization, level-transfer
  or alignment-transfer rates with declared quality flags/sources. Partial
  models must be explicitly acknowledged; incomplete strict models and
  missing required rates raise `MissingCollisionDataError`. Sensitivity-assumed
  rates are labelled as such and are not treated as measured helium data.

### 3.5 Magnetic interaction and statistical equilibrium

`calculate_magnetic_interaction(radiation, atomic_system, magnetic_field_T,
settings, collision_model)` performs one combined calculation:

1. Frames the field vector and builds the exact within-term field-dressed
   Hamiltonian blocks for each fixed `M`.
2. Solves the steady-state Hermitian density-matrix equation for the lower
   and upper blocks (90 real unknowns) with trace normalization, radiative
   absorption/stimulation/spontaneous emission and any explicit collision
   superoperator.
3. Returns the density matrix, alignment diagnostics, Hanle response and
   exact field-dressed Zeeman components with warnings and solver diagnostics.

### 3.6 Polarised synthesis and transfer

`synthesize_polarized_spectrum(...)` accepts either recomputed or
precomputed magnetic results. It:

1. Evaluates line profiles at the requested wavelength/frequency grid.
2. Builds field-dressed emission/absorption/stimulated/magneto-optical
   coefficients (`PolarizedLineCoefficients`).
3. Assembles the 4×4 propagation matrix `K` and emission vector `j` in the
   fixed EQ-063a Stokes convention.
4. Solves the homogeneous-slab transfer equation exactly for the requested
   geometry and boundary.
5. Returns a `SynthesisResult` with arrays, units, convention manifest,
   provenance, validation and diagnostics.

### 3.7 Integrated output and persistence

`run_engine(config, base_dir, output_dir, output_stem)` returns an
`EngineRunResult` containing:

- status (`success` or a structured failure),
- the input configuration and its SHA-256,
- component summaries for every stage (atomic registry, Hamiltonian/Zeeman,
  radiation tensors, SEE, Hanle, collisions, polarized coefficients, transfer,
  validation),
- the embedded `SynthesisResult`,
- provenance (`result_origin = "generated_computational_result"`,
  `is_observation = false`, `hazel_used = false`),
- warnings, missing parameters, limitations and output paths.

`SynthesisResult.save_hdf5()` stores wavelength and Stokes arrays plus
metadata JSON; `load_hdf5()` round-trips the arrays bitwise. Fixed inputs
produce deterministic results with a static build date (no wall-clock
timestamps in scientific outputs).

`run_batch` executes a JSON manifest of jobs (inline or file configurations),
writes per-job `result.json` and `result.h5`, and a batch summary with
statuses, hashes, errors and missing inputs. Jobs with incomplete
configurations or failed calculations are recorded explicitly, not silently
skipped.

---

## 4. Repository data and evidence layout

| Path | Role |
|---|---|
| `data/he_i_10830_atomic_model.json` | Packaged M2-A atomic model (levels, transitions, derived quantities, gaps, provenance). |
| `data/atomic_data_registry.json` | Atomic registry artifact with source provenance and quality statuses. |
| `reference_data/ExoData/` | Seven SHA-256-verified read-only reference files (five derived tables/notes and two verbatim HAZEL2 MIT reference files) used by the provenance/collision catalogue/Hazel checks. Raw NIST snapshots are not bundled. |
| `examples/inputs/`, `examples/outputs/` | Representative model configuration and stored reference results. |
| `results/validation/` | Stored validation campaign, HAZEL benchmark, recovery and performance evidence. |
| `results/figures/` | Figures generated from the stored reference outputs. |
| `LICENSING.md`, `THIRD_PARTY_NOTICES.md` | Project licensing status and third-party attributions (HAZEL2 MIT, NIST, literature, dependencies). |

---

## 5. Runtime dependencies and environment

- **Core:** Python ≥ 3.11, NumPy, SciPy (`scipy.special.wofz`,
  `scipy.linalg.expm`), h5py (HDF5 persistence).
- **Tests/figures:** pytest, matplotlib.
- **Optional external benchmark backend:** HAZEL 2.0 built from source in an
  isolated WSL2 environment (not required, not installed and not bundled; only
  two verbatim MIT-licensed reference files are included for provenance).
- **No cloud, GPU, network, or database runtime dependency** for the model
  itself. The default atomic model is loaded from the packaged JSON; the
  collision catalogue uses the bundled reference subset.

---

## 6. Architectural boundaries

- **Single homogeneous slab:** the transfer layer has one local medium and one
  boundary condition; there is no layer stratification or spatial ray
  integration.
- **Unpolarized pumping only:** the radiation layer supplies K = 0, 2 tensor
  moments; K = 1 polarization pumping is not implemented.
- **Line-only coefficients:** no continuum, scattering phase matrix, line
  overlap or other species.
- **Closed two-term atomic system:** fractional trace normalized to one; no
  absolute abundance, ionization/recombination balance or external population
  sources.
- **No inversion layer:** the repository contains forward synthesis only;
  synthetic template-grid recovery scripts are evidence artifacts, not an
  inference engine.
