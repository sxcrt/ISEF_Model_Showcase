# Examples

This directory contains one complete, representative model input and output
pair plus archived outputs from the intermediate reference suites.

## Files

| Path | Description |
|---|---|
| `inputs/end_to_end_slab.json` | Reference configuration for the integrated homogeneous-slab calculation: collimated unpolarized beam, B = 50 G along z, line of sight 60° from z, 41-point vacuum grid 1082.6–1083.4 nm, Doppler width 12 km/s, optical depth τ = 0.5, collision-free baseline, physical SI output. |
| `outputs/end_to_end_result.json` | Stored result of the reference configuration: full standardised `SynthesisResult`, component diagnostics, provenance, warnings and limitations. |
| `outputs/end_to_end_result.h5` | HDF5 persistence of the same wavelength and Stokes I/Q/U/V arrays with metadata. |
| `outputs/end_to_end_manifest.json` | Manifest of the reference run (checks, SHA-256 hashes, warnings, limitations). |
| `outputs/radiation_alignment_reference.json` | Stored outputs of the radiation-field, atomic-alignment and Hanle example suite (used for Figure 2). |
| `outputs/magnetic_collision_reference.json` | Stored outputs of the Hanle, Zeeman, combined magnetic-interaction and collision-sensitivity example suite (used for Figures 2–3). |
| `outputs/stokes_synthesis_reference.json` | Stored outputs of the polarized Stokes-synthesis example suite. |
| `run_end_to_end.py` | Small driver that re-runs the reference configuration through `run_engine` and writes `result.json` and `result.h5`. |

## Running the example

From the repository root:

```bash
python examples/run_end_to_end.py --output-dir examples/outputs/reproduced_end_to_end
```

The reference outputs are synthetic calculations, not observations. Local
filesystem paths and internal stage labels in the copied reference JSON/HDF5
files were normalised to repository-relative paths and descriptive names;
numerical arrays are unchanged. The end-to-end reference result was regenerated
from the packaged model and the current input configuration, and its Stokes
arrays are bitwise identical to the validated v1.0.0 reference arrays.

The figures in `results/figures/` can be regenerated from these stored outputs
with:

```bash
python results/make_reference_figures.py
```
