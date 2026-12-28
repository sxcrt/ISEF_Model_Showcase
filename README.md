# He I 10830 Atomic-Polarization Forward Model

A self-contained, inspectable copy of the ISEF computational model: a
pure-Python/NumPy/SciPy implementation of He I 10830 Å atomic polarization and
polarized radiative transfer through a homogeneous local slab.

**Model version:** 1.0.0  
**Validated implementation date:** 2026-12-24  
**Release-hygiene review:** 2026-12-28  
**Status of this repository:** presentation/showcase copy of the validated
model code and evidence. Scientific equations, numerical algorithms and
physical parameters are unchanged from the validated v1.0.0 engine; review
edits are limited to packaging, provenance/attribution, descriptive labels and
non-scientific paths.

> **Scope statement.** This is a local atomic-polarization and single-slab
> polarized spectral-synthesis model. It is **not** a complete planetary
> transit or 3-D atmosphere model, does **not** include occultation, escape,
> covering fractions, stellar-disk spatial integration, planetary
> line-of-sight ray integration, a continuum/scattering phase matrix, other
> species, inhomogeneous layers, or magnetic-field inference. No planetary
> magnetic-field detection or inference is implemented or claimed. Solar and
> HAZEL benchmarks do not validate an exoplanet atmosphere.

---

## 1. What the model contains

The model solves the coupled atomic-polarization physics of the He I 10830 Å
triplet (`2^3S_1 → 2^3P_{0,1,2}`) on the NIST two-term M2-A model:

- **Atomic data layer:** levels, fine-structure transitions, Einstein A/f
  coefficients, derived LS-coupling Landé g-factors (explicitly marked as
  derived, not measured), selection rules, provenance and documented missing
  parameters.
- **Radiation-field layer:** user-supplied unpolarized radiation (isotropic,
  collimated beam, finite stellar disk with limb darkening, hemisphere,
  directional components, or precomputed tensor tables), converted to
  irreducible tensor moments `J^K_Q` (K = 0, 2) and Cartesian coherency.
- **Atomic state layer:** full Hermitian 90-real-unknown density-matrix
  statistical equilibrium solve for the lower `J = 1` (3×3) and upper
  `J = 0, 1, 2` (9×9) blocks, with configurable coherent (`flat_multiplet`) or
  secular (`per_transition`) radiative coupling and diagnostics.
- **Magnetism and collisions:** exact within-term field-dressed Hamiltonian
  `H_B = μ_B B (L_z + 2S_z)`, shared once by the Hanle, Zeeman and synthesis
  paths; explicit collision superoperator with strict missing-data policy.
- **Polarized synthesis:** complex Voigt/Doppler line profiles, field-dressed
  polarized emission/absorption/stimulated/magneto-optical coefficients,
  EQ-065 propagation matrix and exact homogeneous-slab transfer via an
  augmented 5×5 matrix exponential (EQ-066a).
- **Standardised output:** Stokes I/Q/U/V in physical SI or normalized units,
  full input provenance, configuration SHA-256, validation checks, warnings,
  limitations, JSON and HDF5 persistence, plus a file-based batch interface.

The detailed mathematical and physical description is in
[`docs/MODEL_METHODOLOGY.md`](docs/MODEL_METHODOLOGY.md); the module map and
data flow are in [`docs/MODEL_ARCHITECTURE.md`](docs/MODEL_ARCHITECTURE.md);
verification evidence is summarised in
[`docs/VALIDATION_AND_LIMITATIONS.md`](docs/VALIDATION_AND_LIMITATIONS.md).

---

## 2. Repository layout

```
ISEF_Model_Showcase/
├── README.md
├── LICENSING.md
├── THIRD_PARTY_NOTICES.md
├── FINAL_RELEASE_READINESS_REPORT.md
├── requirements.txt
├── pyproject.toml
├── src/
│   └── atomic_physics_engine/        Core model package
├── tests/                            Self-contained software test suite
├── examples/
│   ├── inputs/                       Reference configuration
│   ├── outputs/                      Stored reference outputs
│   ├── run_end_to_end.py             Reproduction driver
│   └── README.md
├── results/
│   ├── figures/                      Scientific figures from stored outputs
│   ├── validation/                   Stored validation/benchmark evidence
│   ├── make_reference_figures.py     Figure-generation script
│   └── README.md
├── data/
│   ├── he_i_10830_atomic_model.json  Packaged NIST M2-A atomic model
│   └── atomic_data_registry.json     Atomic data registry/provenance
├── reference_data/
│   └── ExoData/                      SHA-256-verified derived + HAZEL2 reference files
└── docs/
    ├── MODEL_ARCHITECTURE.md
    ├── MODEL_METHODOLOGY.md
    └── VALIDATION_AND_LIMITATIONS.md
```

**Out of scope and intentionally not included:** the ExoData acquisition
system and its full archive/database, the ResearchPlatform web/cloud
infrastructure, research-programme protocol/governance/experiment scripts,
the HAZEL source installation, and all temporary or development-stage files.
The small `reference_data/ExoData/` subset contains seven allowlisted
read-only files: five derived reference tables/notes and two verbatim HAZEL2
reference files (MIT; see `THIRD_PARTY_NOTICES.md`). Raw NIST ASD snapshots are
**not redistributed** because NIST Standard Reference Data terms require prior
permission; the selected NIST-derived values retained in the packaged model and
derived tables carry attribution and citations. See `LICENSING.md` and
`THIRD_PARTY_NOTICES.md`.

---

## 3. Installation and quick start

Requires Python ≥ 3.11. The implementation was validated with Python 3.13.15,
NumPy 2.5.5, SciPy 1.18.1 and h5py 3.16.0; matplotlib and pytest are used for
figures and tests. A virtual environment is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the reference calculation from the repository root:

```bash
python examples/run_end_to_end.py --output-dir examples/outputs/reproduced_end_to_end
```

Run the software test suite:

```bash
python -m pytest tests -q
```

Regenerate the figures from the stored reference outputs:

```bash
python results/make_reference_figures.py
```

The package can also be used directly with `PYTHONPATH=src` (or an editable
install, `pip install -e .`):

```python
from atomic_physics_engine import run_engine

result = run_engine(config, base_dir=".")   # config: JSON-compatible dict
stokes = result.synthesis_result.stokes["values"]  # I, Q, U, V arrays
```

**Configuration and paths.** Configuration files are JSON-compatible
dictionaries. Relative paths such as `atomic_model_file` are resolved against
`base_dir` (the repository root in the commands above), and generated output
records portable repository-relative paths when files are inside the project.
The packaged model is loaded directly and does not require the ExoData
database. Rebuilding the atomic model from primary NIST/ExoData snapshots is
intentionally disabled because those raw snapshots are not redistributed; the
API raises a clear `ProvenanceError` directing users to the packaged model.
Missing configuration/model paths likewise produce explicit
`ValidationError`/`ProvenanceError` messages.

---

## 4. Representative inputs and outputs

The complete reference example is
[`examples/inputs/end_to_end_slab.json`](examples/inputs/end_to_end_slab.json):
collimated unpolarized beam (`occupation = 0.01`, dilution `0.01`), uniform
field `B = 50 G` along `z`, line of sight 60° from `z`, 41 vacuum wavelength
points over 1082.6–1083.4 nm, Doppler width 12 km/s, optical depth `τ = 0.5`,
collision-free baseline, physical SI output.

The stored result is
[`examples/outputs/end_to_end_result.json`](examples/outputs/end_to_end_result.json)
with HDF5 arrays in `end_to_end_result.h5` and manifest metadata in
`end_to_end_manifest.json`. It is a synthetic calculation
(`is_observation = false`) with max |I| ≈ 1.0×10⁻⁹ W m⁻² Hz⁻¹ sr⁻¹ and
polarization fractions up to a few percent (Figure 1).

Primary configuration inputs (see `docs/MODEL_METHODOLOGY.md` for full details):

| Key | Meaning |
|---|---|
| `radiation_field` | Explicit unpolarized radiation field specification |
| `magnetic_field_T` | Finite 3-vector in the chosen magnetic-field frame |
| `wavelength_grid_nm` | Explicit `values` or start/stop/n_points, vacuum or air frame |
| `line_of_sight_world` | Explicit line-of-sight 3-vector |
| `line_profile` | Profile type (Voigt/Doppler), Doppler width, natural/extra Lorentz, bulk velocity |
| `slab` | Number density and exactly one of length or optical depth `tau` |
| `boundary_stokes` | Incident [I, Q, U, V] boundary condition |
| `collisions` | `{"mode": "none"}` or explicit rates with quality flags |

The primary outputs are Stokes I/Q/U/V arrays with units, convention manifest,
wavelength grid, validation status, warnings, missing-parameter records,
execution diagnostics and provenance.

---

## 5. Verification status

### Software tests (this copy)

The showcase test suite contains 116 tests; **116 passed** in the verification
run for this copy. The original suite contains 129 tests; the 13 omitted tests
are the 7 optional WSL2 HAZEL-backend adapter tests and the 6 raw-ExoData/
HAZEL-source reader tests that require the external archive. The showcase
fixture loads the packaged `data/he_i_10830_atomic_model.json` instead of
rebuilding from the external ExoData database. Scientific-result and numerical
assertions are unchanged; packaging assertions were updated for descriptive
labels and for removal of the restricted raw NIST snapshots from the
provenance allowlist. The suite also passes from a fresh clone on Windows and
with LF line endings because byte-pinned reference data are marked `-text` in
`.gitattributes`.
See `docs/VALIDATION_AND_LIMITATIONS.md` for details.

### Existing scientific-validation evidence

- **Systematic validation campaign:** 35/35 tests passed across atomic model
  (6), radiation (5), atomic state (4), Hanle (5), Zeeman (4), collisions (4)
  and polarized synthesis (7). Evidence: `results/validation/validation_campaign.json`.
- **HAZEL 2.0 matched benchmark:** exact Hamiltonian eigenvalues/vectors agree
  across 0–3000 G (max eigenvalue difference ≈ 0.00982 MHz); the formal
  solver using HAZEL's own coefficients agrees to ≈ 10⁻¹⁵ relative to peak I;
  the matched effective two-term synthesis agrees with max difference / peak I
  of 5.40×10⁻⁴ (I), 1.60×10⁻⁶ (Q), 3.04×10⁻⁶ (U) and 4.91×10⁻⁶ (V), with
  correlations > 0.999998. Evidence:
  `results/validation/hazel_comparison_*.json`,
  `hazel_integrated_benchmark.json`.
- **Forward sensitivity (not inversion):** synthetic template-grid recovery
  tests for field magnitude, orientation, radiation anisotropy, collision
  rate, noise and spectral smoothing; documented failure regimes include the
  radiation magic angle, saturated collision rates, high noise and strong
  smoothing. Evidence: `results/validation/injection_recovery.json`.
- **Performance (local CPU):** single SEE solve median ≈ 0.0325 s; 41-point
  Stokes synthesis median ≈ 0.092 s. Evidence:
  `results/validation/performance_benchmarks.json`.
- **Solar data compatibility assessment:** PARTIAL; acquired solar FIRS/GRIS
  data were inspected but no direct engine profile reproduction was attempted
  because the engine lacks multilayer solar atmosphere/continuum/Si I physics.
  Solar data are not exoplanet validation. Evidence:
  `results/validation/solar_benchmark_assessment.json`.

**Important distinction:** passing software tests verifies code behaviour,
conservation laws, internal consistency and benchmark agreement for the
implemented scope. It does **not** prove scientific correctness of missing
physics, real-atmosphere collisional rates, full partial redistribution, or
planetary magnetic-field inference.

---

## 6. Current limitations

1. **Not a transit/atmosphere model:** homogeneous single slab only; no 3-D
   structure, transit geometry/occultation, covering fractions, escape,
   stellar-disk spatial integration, planetary line-of-sight integration,
   continuum/scattering, other species or inhomogeneous/time-dependent layers.
2. **Two-term M2-A model only:** no inter-term/configuration mixing, no
   hyperfine or ³He; exact `H_B` is within-term; weak-field Zeeman is valid
   only below ≈ 818 G and is treated as a diagnostic.
3. **Atomic-data gaps:** measured Landé g-factors and quantitative A/f
   uncertainties are missing (LS estimates are flagged DERIVED); extended
   `3^3` NIST-verified transitions are absent.
4. **Collision-data gaps:** complete rank-resolved/upper/neutral
   depolarization, alignment transfer, `He(2^3S)+H` spin exchange,
   photoionization/recombination and pressure broadening are missing or only
   sensitivity-assumed; no absolute metastable abundance is determined.
5. **Coherence approximation:** off-diagonal field-dressed coherence pairs use
   a documented mean-frequency/mean-upper-decay CRD-like profile approximation;
   full multi-frequency partial redistribution is not implemented.
6. **Radiation limitations:** unpolarized incident radiation only; no K = 1
   polarized pumping; no built-in solar radiation model.
7. **No inversion or observational validation:** no Bayesian/MCMC posterior,
   no magnetic inversion, no planetary He I 10830 transit Stokes Q/U data or
   exoplanet validation. HAZEL's full public five-term/Allen-solar model is
   not physically equivalent to this two-term model and no equivalence is
   claimed.

See [`docs/VALIDATION_AND_LIMITATIONS.md`](docs/VALIDATION_AND_LIMITATIONS.md)
for the full limitation list and readiness verdicts.

---

## 7. Fidelity and provenance of this showcase copy

- The core scientific implementation in `src/atomic_physics_engine/` is
  preserved from the validated v1.0.0 engine. Non-scientific changes made for
  standalone release hygiene are:
  1. `provenance.default_exodata_root()` prefers the bundled read-only
     `reference_data/ExoData/` subset when present.
  2. Tests use the packaged model JSON and reorganized example/validation
     paths; reference files have descriptive names.
  3. Raw NIST ASD snapshots were removed from the distribution and from the
     provenance allowlist; the NIST-derived values needed by the packaged model
     and derived tables remain, with attribution. Model rebuilding from primary
     snapshots is disabled with an explicit error.
  4. Internal prompt/stage labels in code, data and stored artifacts were
     replaced by descriptive module/stage names and keys.
  5. Local absolute filesystem paths in copied JSON/HDF5 artifacts were
     normalised to repository-relative paths, and `.gitattributes` preserves
     the exact bytes of SHA-256-pinned reference files.
- Numerical arrays and scientific parameters are unchanged. The regenerated
  end-to-end reference Stokes arrays are bitwise identical to the validated
  v1.0.0 reference arrays, and all four figures regenerate from the stored
  outputs. End-to-end manifest hashes were updated for the normalised result
  file.
- The original ISEF project was not modified. No new scientific experiments
  were run and no frozen experimental parameters were changed.

---

## 8. Licensing and attribution

- **Project code/documentation:** no open-source license has been selected;
  all rights are reserved by the author(s) pending an explicit decision. See
  [`LICENSING.md`](LICENSING.md). This repository does not force or imply an
  open-source license.
- **HAZEL 2.0:** the two verbatim reference files are MIT-licensed; the full
  copyright and permission notice is reproduced in
  [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- **NIST ASD:** numerical constants and transition data are attributed in
  `THIRD_PARTY_NOTICES.md`; raw NIST SRD snapshots are not redistributed.
- **Python dependencies:** not vendored; they remain under their own licenses.

---

*Prepared for research-supervisor review. Public distribution still requires
owner/school/ISEF disclosure approval and an explicit project-license decision;
do not add raw NIST SRD files back without confirming permission.*
