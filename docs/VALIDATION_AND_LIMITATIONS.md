# Validation, Benchmarks and Limitations

This document records what has been tested, what the tests establish, what
they do **not** establish, and the current limitations of the model.

---

## 1. Software tests versus scientific validation

- **Software tests** check code behaviour, numerical stability, conservation
  and consistency properties, API contracts, provenance handling, file
  persistence and agreement with stored reference artifacts. Passing them is
  necessary but **not sufficient** for scientific correctness.
- **Implemented-scope physical validation** checks analytical limits, known
  symmetries, magnetic-field regimes, polarization geometry and transfer
  properties within the model's documented assumptions.
- **External benchmarks** compare with HAZEL 2.0 for matched subproblems and
  inspect solar data compatibility. None of these establishes planetary
  transit/atmosphere validity or magnetic-field inference capability.

---

## 2. Automated software test suite

### Showcase copy

Run in this repository:

```bash
python -m pytest tests -q
```

**Result:** **116 passed** (verification run for this showcase copy).

The suite covers:
- atomic model content, provenance, derived quantities and validation;
- unit conversions, selection rules and registry round-trips;
- angular-momentum algebra, density-matrix packing and tensor decompositions;
- coordinates, frame rotations and radiation-field tensor moments;
- statistical-equilibrium solver properties and diagnostics;
- Hanle response, critical fields, regime boundaries and orientation scans;
- exact field-dressed Zeeman components and weak/strong-field regimes;
- collision superoperator structure, missing-data policy and sensitivity;
- line profiles, propagation matrix, homogeneous-slab transfer and
  standardized Stokes synthesis;
- integrated `run_engine` workflow, missing-input preflight, single-SEE
  reuse, deterministic repeat, JSON/HDF5 round-trip, batch execution and
  reference-artifact checks.

### Relation to the original test suite

The original validated engine suite contains **129 tests**. The showcase
includes 116 of them:

- **7 omitted tests** in `test_hazel_backend.py` require the optional external
  HAZEL 2.0 WSL2 installation and adapter environment; they are not part of
  the standalone model path (`hazel_used = false`).
- **6 omitted tests** in `test_readers_provenance.py` require the full
  external ExoData archive/database and HAZEL source tree for raw-reader and
  hash tests. The showcase bundles only the small SHA-256-verified reference
  subset needed by the collision catalogue/provenance layer.

Adaptations for standalone packaging:
- `tests/conftest.py` loads the packaged
  `data/he_i_10830_atomic_model.json` with `load_model()` instead of
  rebuilding the model from the external ExoData database;
- test paths point to `results/validation/` and `examples/outputs/` after
  file renaming;
- assertions on scientific results and numerical values are unchanged;
- packaging/provenance assertions were updated when internal stage labels were
  renamed and when raw NIST snapshots (file ids 165/174) were removed from the
  distribution and provenance allowlist (7 bundled reference files remain);
- `.gitattributes` marks `reference_data/ExoData/**` as `-text` so pinned
  bytes and SHA-256 checks match on fresh clones with either CRLF or LF
  working-tree conventions. The 116-test suite passes from a fresh clone.

---

## 3. Implemented-scope physical validation campaign

Evidence: `results/validation/validation_campaign.json` (stored copy of the
35-test campaign).

**Result: 35/35 passed.**

| Category | Tests passed | Representative checks |
|---|---:|---|
| Atomic model | 6/6 | Registry/model validation; transition energies equal level-energy differences; quantum-number/sublevel completeness; E1 selection rules; A/f/dipole consistency; documented gaps retained. |
| Radiation field | 5/5 | Isotropic/anisotropic tensor moments; direction dependence; symmetry cancellations; Cartesian coherency reconstruction. |
| Atomic state | 4/4 | Full Hermitian SEE residual/rank/trace/positivity; closed two-term fractional populations; alignment signs/limits. |
| Hanle physics | 5/5 | Zero-field and weak-field limits; critical-field response; saturation plateau and ambiguity warnings; orientation/frame covariance. |
| Zeeman physics | 4/4 | Zero-field component count (18) and frequency match; strength sum; π/σ polarization geometry; strong-field validity boundary. |
| Collisions | 4/4 | Explicit superoperator; missing-rate errors/flags; monotonic alignment destruction; trace/positivity preservation. |
| Polarized synthesis | 7/7 | Isotropic zero-field polarization suppression; sky-basis rotation and air/vacuum equivalence; Kirchhoff/LTE limits; sky-basis and HDF5/JSON consistency. |

These checks establish internal consistency and analytical-limit behaviour for
the implemented homogeneous-slab scope. They do **not** validate missing
atomic/collision data, full partial redistribution, solar atmospheres or
planetary transit physics.

---

## 4. HAZEL 2.0 reference benchmarks

Stored evidence:
- `results/validation/hazel_comparison_hanle_zeeman.json`
- `results/validation/hazel_comparison_stokes_synthesis.json`
- `results/validation/hazel_integrated_benchmark.json`

HAZEL 2.0 (aasensio/hazel2, package metadata 1.1.0, source commit
`1638c35f2844ae26e95d51c3a18aeab7bc1c65d8`, MIT) was used read-only in an
isolated WSL2 environment as an independent reference. It is not required by
the model and is not installed or executed by this showcase. Two verbatim
HAZEL2 reference files are redistributed under the MIT license; the full
notice is in `THIRD_PARTY_NOTICES.md`.

### 4.1 Exact magnetic Hamiltonian

Field-dressed eigenvalues/eigenvectors were compared with HAZEL's `paschen`
probe for the equivalent LS terms/fine structure across fields 0–3000 G. The
maximum eigenvalue difference was ≈ 0.00982 MHz at the highest field, within
the documented benchmark tolerance. This checks the within-term magnetic
Hamiltonian subproblem only.

### 4.2 Transfer validation using HAZEL's coefficients

Using HAZEL's own net absorption/emission/magneto-optical arrays and boundary
condition at `τ = 1`, this engine's EQ-065/EQ-066a formal solver reproduced
HAZEL Stokes profiles to near machine precision:

| Component | Max abs difference / peak I |
|---|---:|
| I | 2.77×10⁻¹⁵ |
| Q | 7.24×10⁻¹⁶ |
| U | 1.37×10⁻¹⁵ |
| V | 2.36×10⁻¹⁵ |

This isolates the formal transfer solution and Stokes convention.

### 4.3 Matched effective two-term synthesis

The matched benchmark suppresses HAZEL's other lines read-only, matches the
effective line-1 unpolarized radiation moments and uses explicit documented
unit and sky-basis mappings (1e-3 cgs-like→SI intensity conversion;
`Q → −Q`, `U → −U`, `V` unchanged for the 90° sky-basis convention). Results
for the integrated `run_engine` calculation match the earlier reference
synthesis arrays exactly (difference 0.0):

| Component | Max abs difference / peak I | Tolerance | Correlation |
|---|---:|---:|---:|
| I | 5.40×10⁻⁴ | 2×10⁻³ | 0.99999939 |
| Q | 1.60×10⁻⁶ | 2×10⁻⁵ | 0.99999924 |
| U | 3.04×10⁻⁶ | 2×10⁻⁵ | 0.99999955 |
| V | 4.91×10⁻⁶ | 2×10⁻⁵ | 0.99999876 |

Residual differences are documented (NIST vs HAZEL atomic constants,
CODATA vs legacy constants, profile/wavelength representation, residual
other-line pumping, off-diagonal coherence approximation). No tolerance was
tuned to force agreement.

**Not equivalent:** HAZEL's public five-term/four-line Allen-solar/CLV model
is a different physical model and is not claimed equivalent. The radiation/
alignment stage could not be compared directly because HAZEL does not expose
equivalent internal atomic tensors/arbitrary radiation tensors through its
public interface.

---

## 5. Forward-model sensitivity / recovery checks

Evidence: `results/validation/injection_recovery.json`.

These are **forward-model template-grid sensitivity checks, not an
inversion** (`inversion_algorithm_implemented = false`,
`test_type = forward_model_parameter_recovery_not_full_inversion`).

Reported findings:
- Injected off-grid field `B = 0.003 T` recovered to ≈ 2.4% relative error
  with replicate standard deviation ≈ 2.1×10⁻⁴ T.
- Orientation recovery succeeds away from the radiation magic angle
  (~54.7°) but fails near it.
- Radiation anisotropy recovers to the 5° grid resolution.
- Collision depolarization rate `1×10⁵ s⁻¹` recovers on the grid; rates
  ≥ `1×10⁶ s⁻¹` become non-identifiable below the `1×10⁻⁴` noise floor.
- Noise ≥ `1×10⁻³` and Gaussian smoothing FWHM `0.15 nm` degrade or fail
  recovery.
- Known degeneracies remain: `B → −B`, 90° Van Vleck ambiguity, parameter
  coupling.

These results demonstrate forward sensitivity and failure regimes, not a
posterior, detection or planetary inference.

---

## 6. Performance benchmarks

Evidence: `results/validation/performance_benchmarks.json`.

Measured on local Intel i7-13700 (24 logical CPUs), ~15.7 GB RAM, Windows 11,
Python 3.13.15, NumPy 2.5.5, SciPy 1.18.1, h5py 3.16.0:

| Benchmark | Result |
|---|---:|
| Single SEE solve (median) | ≈ 0.0325 s |
| Single 41-point Stokes synthesis (median) | ≈ 0.092 s |
| Wavelength scaling 11→161 points | ≈ 0.086 → 0.110 s; linear fit R² ≈ 0.97 |
| Python tracemalloc peak | ≈ 0.74 MB |
| 8-job sequential batch | ≈ 0.70 s total |

The implementation is CPU-bound and single-threaded for a single synthesis.
Small-batch Windows process pools were slower than sequential execution due to
spawn/import overhead. No GPU backend is implemented or assumed beneficial.

---

## 7. Solar data assessment

Evidence: `results/validation/solar_benchmark_assessment.json`.

Acquired solar FIRS 2023-09-20 L1.5/L2 HAZEL and GREGOR/GRIS quiet-Sun/
sunspot data were inspected (dimensions, wavelength range, calibration,
uncertainty availability, HAZEL Level-2 products). The overall assessment is
**PARTIAL**:
- no direct engine profile reproduction was attempted;
- the engine lacks multilayer solar chromosphere/photosphere stratification,
  continuum/limb darkening, Si I blends and five-term solar radiative
  transfer;
- forcing a homogeneous two-term slab fit to solar observations would be
  physically invalid;
- solar data are not exoplanet observations or exoplanet validation.

---

## 8. Readiness verdicts

From `results/validation/validation_summary.json` (16 categories):

| Category | Verdict |
|---|---|
| Atomic data infrastructure | PARTIAL |
| He I atomic model | PARTIAL |
| Radiation-field calculations | PASS |
| Atomic alignment | PASS |
| Density-matrix solver | PASS |
| Hanle physics | PASS |
| Zeeman physics | PASS |
| Collision handling | PARTIAL |
| Polarized emission | PARTIAL |
| Polarized absorption | PARTIAL |
| Stokes synthesis | PASS |
| HAZEL integration | PASS |
| Physical validation | PARTIAL |
| Solar benchmarking | PARTIAL |
| Performance | PASS |
| Reproducibility | PASS |

**Overall:** conditionally ready as an atomic forward component for local
homogeneous-slab calculations; **not ready** for planetary transit/3-D
atmosphere modelling or magnetic-field inference. No category is FAIL or NOT
TESTED, and PASS verdicts refer only to the documented scope.

---

## 9. Known limitations (summary)

1. Homogeneous single slab only; no 3-D/transit/atmosphere/occultation/
   escape/covering-fraction/stellar-disk/LOS-integration/continuum/scattering/
   multilayer physics or other species.
2. Two-term M2-A LS-coupling model only; no inter-term/hyperfine/³He;
   measured Landé g and quantitative A/f uncertainties missing.
3. Weak-field Zeeman is diagnostic only above ≈ 818 G; exact within-term
   field-dressed solution is normative.
4. Radiation is unpolarized only; no K = 1 polarized pumping or built-in
   solar model.
5. Collision rates are sparse/incomplete or sensitivity-assumed; many
   processes missing; absolute metastable abundance undetermined.
6. Off-diagonal field-dressed coherence pairs use the documented
   mean-frequency/mean-upper-decay CRD-like approximation, not full PRD.
7. No inversion, Bayesian/MCMC posterior, detection claim or exoplanet
   observational validation; synthetic recovery checks are forward-only.
8. HAZEL public five-term model is not physically equivalent; matched
   comparison required read-only line suppression and explicit unit/basis
   mappings.
9. Performance is hardware/environment-specific and CPU-only.

---

## 10. What would be needed for broader claims

- Measured atomic Landé g-factors, quantitative A/f uncertainties and
  NIST-verified extended transitions.
- Complete rank-resolved collision/photoionization/recombination/pressure-
  broadening data and absolute metastable population balance.
- Full multi-frequency partial redistribution beyond the coherence-pair
  approximation.
- Continuous/multilayer/3-D atmosphere, transit geometry and occultation,
  stellar-disk spatial integration, continuum/scattering phase matrix and
  other species.
- A separately validated inversion/retrieval algorithm and real planetary
  He I 10830 transit spectropolarimetric (Stokes Q/U) observations.

None of these is implemented or claimed in this repository.
