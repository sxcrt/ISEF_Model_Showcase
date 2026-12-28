"""WSL-side HAZEL 2.0 runner for the ISEF Atomic Physics Engine adapter.

This file is executed by the isolated WSL Python environment that has HAZEL 2.0
installed. It deliberately imports ONLY the standard library, numpy and hazel;
it never imports the Windows-side ISEF package. Communication is through JSON
files whose paths are passed on the command line.

Modes:
    --probe
        Import HAZEL and report backend/runtime metadata as JSON on stdout.
    --job JOB_JSON --output RESULT_JSON
        Run one He I chromosphere slab synthesis using HAZEL's public
        programmatic API and write a structured result JSON file.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import sys
import tempfile
import time
import traceback
import warnings
from pathlib import Path

SUPPORTED_MODEL = "hazel2_helium_5term_4line"
SUPPORTED_LINES = {"10830": 1, "3888": 2, "7065": 3, "5876": 4}


class _ListHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.records.append(f"{record.levelname}: {record.getMessage()}")
        except Exception:  # pragma: no cover - defensive
            self.records.append("Logging record could not be formatted")


def _probe() -> dict:
    import numpy as np
    import scipy
    import hazel

    return {
        "status": "ok",
        "backend_identifier": "hazel2_wsl",
        "hazel_version": getattr(hazel, "__version__", "unknown"),
        "hazel_file": str(Path(hazel.__file__).resolve()),
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "hazel_source_checkout_detected": "/hazel2_work/"
        in str(Path(hazel.__file__).resolve()),
    }


def _float_dict(mapping) -> dict:
    out = {}
    for key, value in mapping.items():
        try:
            out[str(key)] = float(value)
        except (TypeError, ValueError):
            out[str(key)] = value
    return out


def _run_job(request: dict) -> dict:
    import numpy as np
    import hazel

    started = time.perf_counter()
    warnings_list: list[str] = []
    logs: list[str] = []
    log_handler = _ListHandler()
    # HAZEL clears/replaces handlers on the "model" logger inside Model and
    # Hazel_atmosphere constructors, so capture by propagating to the root logger.
    model_logger = logging.getLogger()
    model_logger.addHandler(log_handler)

    try:
        if request.get("atomic_model") != SUPPORTED_MODEL:
            raise ValueError(
                f"runner supports only atomic_model={SUPPORTED_MODEL!r}, "
                f"got {request.get('atomic_model')!r}"
            )
        line = str(request.get("line", "10830"))
        if line not in SUPPORTED_LINES:
            raise ValueError(f"unsupported HAZEL line {line!r}")

        grid = request["wavelength_grid"]
        if grid.get("frame") != "air":
            raise ValueError("HAZEL runner accepts air-frame wavelengths only")
        start_nm = float(grid["start_nm"])
        stop_nm = float(grid["stop_nm"])
        n_points = int(grid["n_points"])
        if not (np.isfinite(start_nm) and np.isfinite(stop_nm)):
            raise ValueError("non-finite wavelength grid")
        if stop_nm <= start_nm or n_points < 2:
            raise ValueError("invalid wavelength grid")
        # HAZEL native wavelength unit is Angstrom.
        start_A = start_nm * 10.0
        stop_A = stop_nm * 10.0

        atm = request["atmosphere"]
        height = float(atm["height_arcsec"])
        tau = float(atm["tau"])
        vbulk = float(atm["bulk_velocity_km_s"])
        deltav = float(atm["doppler_width_km_s"])
        beta = float(atm["beta"])
        damping_a = float(atm["damping_a"])
        ff = float(atm["filling_factor"])

        field = request["magnetic_field"]
        bx = float(field["bx_g"])
        by = float(field["by_g"])
        bz = float(field["bz_g"])
        ref_frame = str(field["reference_frame"])

        los = request["line_of_sight"]
        los_vec = [
            float(los["theta_deg"]),
            float(los["chi_deg"]),
            float(los["gamma_deg"]),
        ]

        bnd = request["boundary_condition"]
        boundary = [float(bnd["i"]), float(bnd["q"]), float(bnd["u"]), float(bnd["v"])]

        numerical = request.get("numerical", {})
        verbose = int(numerical.get("verbose", 0))
        if numerical.get("working_mode", "synthesis") != "synthesis":
            raise ValueError("only synthesis mode is supported")

        with tempfile.TemporaryDirectory(prefix="isef_hazel2_job_") as tmpdir:
            old_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    mod = hazel.Model(working_mode="synthesis", verbose=verbose)
                    mod.add_spectral(
                        {
                            "Name": "spec1",
                            "Wavelength": [start_A, stop_A, n_points],
                            "topology": "ch1",
                            "LOS": los_vec,
                            "Boundary condition": boundary,
                        },
                        0,
                    )
                    mod.add_chromosphere(
                        {
                            "Name": "ch1",
                            "Spectral region": "spec1",
                            "Height": height,
                            "Line": line,
                            "Wavelength": [start_A, stop_A],
                            "Reference frame": ref_frame,
                            "Coordinates for magnetic field vector": "cartesian",
                        }
                    )
                    mod.setup()
                    mod.atmospheres["ch1"].set_parameters(
                        [bx, by, bz, tau, vbulk, deltav, beta, damping_a], ff
                    )
                    mod.synthesize()

                    spectrum = mod.spectrum["spec1"]
                    wavelength_air_nm = (
                        np.asarray(spectrum.wavelength_axis, dtype=float) / 10.0
                    )
                    stokes = np.asarray(spectrum.stokes, dtype=float)
                    for w in caught:
                        warnings_list.append(f"{w.category.__name__}: {w.message}")

                if stokes.shape != (4, n_points):
                    raise RuntimeError(
                        f"HAZEL returned Stokes shape {stokes.shape}, expected {(4, n_points)}"
                    )
                if not np.all(np.isfinite(wavelength_air_nm)):
                    raise RuntimeError("HAZEL returned non-finite wavelengths")
                if not np.all(np.isfinite(stokes)):
                    raise RuntimeError("HAZEL returned non-finite Stokes values")

                atm_obj = mod.atmospheres["ch1"]
                params_actual = _float_dict(atm_obj.parameters)
                los_actual = [
                    float(v) for v in np.asarray(spectrum.los, dtype=float).ravel()
                ]
                boundary_single = getattr(spectrum, "boundary_single", None)
                if boundary_single is not None:
                    boundary_single = [
                        float(v)
                        for v in np.asarray(boundary_single, dtype=float).ravel()
                    ]

                hazel_config = {
                    "hazel_version": getattr(hazel, "__version__", "unknown"),
                    "hazel_file": str(Path(hazel.__file__).resolve()),
                    "python_version": sys.version.split()[0],
                    "working_mode": str(mod.working_mode),
                    "verbose": int(mod.verbose),
                    "use_nlte": bool(getattr(mod, "use_nlte", False)),
                    "n_pixels": int(getattr(mod, "n_pixels", 1)),
                    "n_randomization": int(getattr(mod, "n_randomization", 1)),
                    "spectral_region": {
                        "name": "spec1",
                        "requested_wavelength_A": [start_A, stop_A, n_points],
                        "requested_wavelength_nm_air": [start_nm, stop_nm, n_points],
                        "wavelength_grid_values_air_nm": [
                            float(v) for v in wavelength_air_nm
                        ],
                        "topology": "ch1",
                        "los_deg": los_actual,
                        "mu": float(getattr(spectrum, "mu", float("nan"))),
                        "boundary_condition_requested": boundary,
                        "boundary_single": boundary_single,
                        "normalization": str(
                            getattr(spectrum, "normalization", "unknown")
                        ),
                        "instrumental_profile": None,
                    },
                    "chromosphere": {
                        "name": "ch1",
                        "height_arcsec": float(atm_obj.height),
                        "active_line": str(atm_obj.active_line),
                        "line_to_index": {
                            str(k): int(v) for k, v in atm_obj.line_to_index.items()
                        },
                        "active_transition_index": int(
                            atm_obj.line_to_index[atm_obj.active_line]
                        ),
                        "multiplets_wavelength_A": _float_dict(atm_obj.multiplets),
                        "reference_frame": str(atm_obj.reference_frame),
                        "coordinates_B": str(atm_obj.coordinates_B),
                        "parameters_actual": params_actual,
                        "wavelength_range_requested_A": [start_A, stop_A],
                    },
                    "hazel_internal_defaults_verified_from_source": {
                        "c_hazel_isti_stimulated_emission": 1,
                        "c_hazel_imag_magnetic_field": 1,
                        "c_hazel_idep_depolarizing_collisions": 0,
                        "c_hazel_use_paschen_back": 1,
                        "c_hazel_use_atomic_pol": 1,
                        "use_mag_opt_RT": 1,
                        "use_stim_emission_RT": 1,
                        "radiation_tables": "Allen solar continuum/CLV (hardcoded)",
                        "j10_net_circular_polarization": 0.0,
                    },
                    "warnings_count": len(warnings_list),
                    "log_messages_count": len(log_handler.records),
                }
                elapsed = time.perf_counter() - started
                return {
                    "status": "ok",
                    "backend": _probe(),
                    "atomic_model": {
                        "identifier": SUPPORTED_MODEL,
                        "line": line,
                        "hazel_line_index": int(atm_obj.line_to_index[line]),
                        "hazel_atom_read_by_python_path": False,
                        "hardcoded_model_commit": "1638c35f2844ae26e95d51c3a18aeab7bc1c65d8",
                    },
                    "wavelength_air_nm": [float(v) for v in wavelength_air_nm],
                    "stokes": {
                        "I": [float(v) for v in stokes[0]],
                        "Q": [float(v) for v in stokes[1]],
                        "U": [float(v) for v in stokes[2]],
                        "V": [float(v) for v in stokes[3]],
                    },
                    "hazel_actual_configuration": hazel_config,
                    "warnings": warnings_list,
                    "logs": list(log_handler.records),
                    "execution": {
                        "status": "ok",
                        "solver_error_code": 0,
                        "elapsed_s": float(elapsed),
                    },
                }
            finally:
                os.chdir(old_cwd)
    except Exception as exc:  # noqa: BLE001 - convert all backend errors to structured payload
        elapsed = time.perf_counter() - started
        message = str(exc).strip() or f"{type(exc).__name__} (no message)"
        if type(exc).__name__ == "NumericalErrorHazel":
            message = (
                "HAZEL returned error code 1 (hazel.exceptions.NumericalErrorHazel)"
            )
        return {
            "status": "failed",
            "error_type": type(exc).__name__,
            "error_message": message,
            "traceback": traceback.format_exc(),
            "warnings": warnings_list,
            "logs": list(log_handler.records),
            "execution": {
                "status": "failed",
                "solver_error_code": 1,
                "elapsed_s": float(elapsed),
            },
        }
    finally:
        try:
            model_logger.removeHandler(log_handler)
        except Exception:  # pragma: no cover
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--job", type=str)
    parser.add_argument("--output", type=str)
    args = parser.parse_args(argv)

    if args.probe:
        try:
            print(json.dumps(_probe(), allow_nan=False))
            return 0
        except Exception as exc:  # noqa: BLE001
            print(
                json.dumps(
                    {
                        "status": "failed",
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                        "traceback": traceback.format_exc(),
                    }
                )
            )
            return 1

    if not args.job or not args.output:
        parser.error("--job and --output are required unless --probe is used")

    try:
        with open(args.job, "r", encoding="utf-8") as f:
            job = json.load(f)
        payload = _run_job(job["request"])
    except Exception as exc:  # noqa: BLE001
        payload = {
            "status": "failed",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "traceback": traceback.format_exc(),
            "warnings": [],
            "logs": [],
            "execution": {
                "status": "failed",
                "solver_error_code": 1,
                "elapsed_s": 0.0,
            },
        }

    try:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, allow_nan=False)
            f.write("\n")
    except Exception as exc:  # noqa: BLE001
        print(
            f"runner could not write output JSON: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 2

    return 0 if payload.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
