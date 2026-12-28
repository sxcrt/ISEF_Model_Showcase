"""HAZEL 2.0 backend adapter (Windows -> WSL2 isolated installation).

The adapter is the only place that talks to HAZEL. It validates a
backend-independent `SynthesisRequest`, invokes the WSL-side runner, and
returns a standardized `SynthesisResult`. The rest of the engine never imports
HAZEL or touches its internal objects.

No HAZEL source code is modified; the backend reads its own built-in 5-term
helium model. The adapter does not use ExoData or the Phase-One atomic data
registry.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..errors import (
    BackendConfigurationError,
    BackendError,
    BackendSynthesisError,
    BackendUnavailableError,
)
from ..output import (
    OUTPUT_SCHEMA_VERSION,
    STOKES_COLUMNS,
    SynthesisResult,
    canonical_json_sha256,
    validate_standard_output,
)
from .base import (
    HAZEL2_HELIUM_MODEL_ID,
    HAZEL2_SUPPORTED_LINES,
    BoundaryCondition,
    ChromosphereSlab,
    LineOfSight,
    MagneticField,
    NumericalSettings,
    RadiationAssumptions,
    SynthesisRequest,
    WavelengthGrid,
    atomic_model_metadata,
)

ADAPTER_IDENTIFIER = "hazel2_wsl"
ADAPTER_VERSION = "1.0.0"
DEFAULT_WSL_DISTRO = "Ubuntu"
DEFAULT_WSL_PYTHON = "<hazel2_env>/bin/python"
DEFAULT_TIMEOUT_S = 180.0
EXPECTED_SOURCE_COMMIT = "1638c35f2844ae26e95d51c3a18aeab7bc1c65d8"


def _sha256_file(path: Path) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def windows_to_wsl_path(path: str | Path) -> str:
    """Convert an absolute Windows drive path (e.g. C:\\x) to /mnt/c/x."""
    p = Path(path).resolve()
    text = str(p)
    if text.startswith("\\\\"):
        raise BackendConfigurationError(
            f"UNC/WSL-UNC paths are not supported for adapter transfer: {text}"
        )
    drive = p.drive
    if len(drive) != 2 or drive[1] != ":":
        raise BackendConfigurationError(
            f"expected an absolute Windows drive path, got {text}"
        )
    rest = text[len(drive) :].replace("\\", "/")
    if not rest.startswith("/"):
        rest = "/" + rest
    return f"/mnt/{drive[0].lower()}{rest}"


class Hazel2WSLBackend:
    """Adapter for HAZEL 2.0 running in an isolated WSL2 virtual environment."""

    identifier = ADAPTER_IDENTIFIER

    def __init__(
        self,
        *,
        distro: str | None = None,
        python_path: str | None = None,
        wsl_executable: str | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        runner_path: str | Path | None = None,
        manifest_path: str | Path | None = None,
        executor: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        self.distro = distro or os.environ.get(
            "ISEF_HAZEL_WSL_DISTRO", DEFAULT_WSL_DISTRO
        )
        self.python_path = python_path or os.environ.get(
            "ISEF_HAZEL_WSL_PYTHON", DEFAULT_WSL_PYTHON
        )
        self.wsl_executable = wsl_executable or shutil.which("wsl") or "wsl"
        self.timeout_s = float(timeout_s)
        self.runner_path = Path(
            runner_path or Path(__file__).with_name("hazel2_runner.py")
        ).resolve()
        project_root = Path(__file__).resolve().parents[3]
        self.manifest_path = Path(
            manifest_path
            or os.environ.get("ISEF_HAZEL2_MANIFEST")
            or (project_root / "third_party" / "hazel2" / "install_manifest.json")
        )
        self.executor = executor
        self.env = dict(env) if env is not None else {}
        self._probe_cache: dict[str, Any] | None = None
        self._manifest = self._load_manifest()

    # ------------------------------------------------------------------
    # Backend metadata / discovery
    # ------------------------------------------------------------------
    def _load_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            return {}
        try:
            with open(self.manifest_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            return {}

    def manifest_sha256(self) -> str | None:
        return _sha256_file(self.manifest_path)

    def _runner_sha256(self) -> str | None:
        return _sha256_file(self.runner_path)

    def _wsl_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["WSL_UTF8"] = "1"
        env.update(self.env)
        return env

    def _run_wsl(self, args: list[str]) -> subprocess.CompletedProcess:
        if not self.wsl_executable:
            raise BackendUnavailableError("wsl executable was not found")
        if not self.runner_path.exists():
            raise BackendUnavailableError(
                f"HAZEL runner script not found: {self.runner_path}"
            )
        runner_wsl = windows_to_wsl_path(self.runner_path)
        cmd = [
            self.wsl_executable,
            "-d",
            self.distro,
            "--",
            self.python_path,
            runner_wsl,
            *args,
        ]
        try:
            return subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_s,
                env=self._wsl_env(),
                check=False,
            )
        except FileNotFoundError as exc:
            raise BackendUnavailableError(
                f"could not launch WSL executable {self.wsl_executable!r}: {exc}"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise BackendSynthesisError(
                f"WSL/HAZEL command timed out after {self.timeout_s:g} s",
                details={
                    "timeout_s": self.timeout_s,
                    "stdout_tail": (exc.stdout or "")[-2000:]
                    if isinstance(exc.stdout, str)
                    else "",
                    "stderr_tail": (exc.stderr or "")[-2000:]
                    if isinstance(exc.stderr, str)
                    else "",
                },
            ) from exc
        except OSError as exc:
            raise BackendUnavailableError(f"could not launch WSL: {exc}") from exc

    def probe(self, *, refresh: bool = False) -> dict[str, Any]:
        """Check that the WSL HAZEL backend imports and report runtime metadata."""
        if self._probe_cache is not None and not refresh:
            return dict(self._probe_cache)
        proc = self._run_wsl(["--probe"])
        payload: dict[str, Any] | None = None
        stdout = (proc.stdout or "").strip()
        if stdout:
            for line in reversed(stdout.splitlines()):
                line = line.strip()
                if not line:
                    continue
                try:
                    candidate = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(candidate, dict):
                    payload = candidate
                    break
        if payload is None:
            # Try parsing the whole stdout in case WSL added noise before JSON.
            start = stdout.find("{")
            if start >= 0:
                try:
                    candidate = json.loads(stdout[start:])
                    if isinstance(candidate, dict):
                        payload = candidate
                except json.JSONDecodeError:
                    payload = None
        if payload is None:
            detail = (proc.stderr or stdout or "").strip()[-1500:]
            raise BackendUnavailableError(
                "HAZEL backend did not return probe metadata "
                f"(exit code {proc.returncode}): {detail or 'no output'}"
            )
        if proc.returncode != 0 or payload.get("status") != "ok":
            raise BackendUnavailableError(
                "HAZEL backend probe failed: "
                f"{payload.get('error_type', 'Error')}: {payload.get('error_message', '')}"
            )
        if payload.get("hazel_source_checkout_detected"):
            raise BackendUnavailableError(
                "HAZEL was imported from the source checkout instead of the "
                f"installed virtual environment: {payload.get('hazel_file')}"
            )
        if (
            not payload.get("hazel_version")
            or payload.get("hazel_version") == "unknown"
        ):
            raise BackendUnavailableError(
                f"HAZEL version could not be determined: {payload.get('hazel_version')!r}"
            )
        self._probe_cache = payload
        return dict(payload)

    def is_available(self) -> bool:
        try:
            self.probe()
            return True
        except BackendError:
            return False

    def info(self) -> dict[str, Any]:
        """Return merged runtime + recorded installation provenance for HAZEL."""
        probe = self.probe()
        manifest = self._manifest
        env = manifest.get("install_environment", {})
        return {
            "identifier": ADAPTER_IDENTIFIER,
            "name": "HAZEL 2.0 (aasensio/hazel2)",
            "software_version": str(probe.get("hazel_version")),
            "package_version_recorded": manifest.get("version"),
            "source_commit": manifest.get("source_commit", EXPECTED_SOURCE_COMMIT),
            "source_tag_base": manifest.get("git_tag"),
            "source_commit_date": manifest.get("source_commit_date"),
            "source_url": manifest.get(
                "repository", "https://github.com/aasensio/hazel2"
            ),
            "documentation_url": manifest.get(
                "documentation", "https://aasensio.github.io/hazel2/"
            ),
            "license": manifest.get("license", "MIT"),
            "license_file": manifest.get("license_file"),
            "license_sha256": manifest.get("license_sha256"),
            "source_modified": manifest.get("source_modified", False),
            "source_files_verified": manifest.get("source_files_verified", {}),
            "install_manifest_path": str(self.manifest_path),
            "install_manifest_sha256": self.manifest_sha256(),
            "bridge": {
                "type": "WSL2 subprocess JSON bridge",
                "wsl_executable": self.wsl_executable,
                "wsl_distro": self.distro,
                "wsl_python": self.python_path,
                "runner_script": str(self.runner_path),
                "runner_script_sha256": self._runner_sha256(),
                "timeout_s": self.timeout_s,
            },
            "runtime": probe,
            "installation": {
                "wsl_distro_pretty_name": env.get("wsl_distro_pretty_name"),
                "wsl_kernel": env.get("wsl_kernel"),
                "python_version_recorded": env.get("python_version"),
                "gfortran_version": env.get("gfortran_version"),
                "gcc_version": env.get("gcc_version"),
                "build_system": env.get("build_system"),
                "virtualenv": env.get("virtualenv"),
                "source_checkout": env.get("source_checkout"),
            },
        }

    # ------------------------------------------------------------------
    # Request construction helpers (explicit, validated, stateless)
    # ------------------------------------------------------------------
    def select_atomic_model(
        self, atomic_model: str = HAZEL2_HELIUM_MODEL_ID, line: str = "10830"
    ) -> dict[str, Any]:
        meta = atomic_model_metadata(atomic_model)
        line = str(line)
        if line not in HAZEL2_SUPPORTED_LINES:
            raise BackendConfigurationError(
                f"unsupported HAZEL line {line!r}; supported: {sorted(HAZEL2_SUPPORTED_LINES)}"
            )
        selected = dict(meta)
        selected["active_line"] = line
        selected["active_transition_index"] = HAZEL2_SUPPORTED_LINES[line]
        selected["active_transition"] = next(
            item for item in meta["transitions"] if item["line"] == line
        )
        return selected

    def configure_spectral_region(
        self,
        start_nm: float,
        stop_nm: float,
        n_points: int,
        frame: str = "air",
    ) -> WavelengthGrid:
        grid = WavelengthGrid(
            start_nm=start_nm, stop_nm=stop_nm, n_points=n_points, frame=frame
        )
        grid.validate()
        return grid

    def set_atmosphere(self, **kwargs: Any) -> ChromosphereSlab:
        atm = ChromosphereSlab(**kwargs)
        atm.validate()
        return atm

    def set_magnetic_field(self, **kwargs: Any) -> MagneticField:
        field = MagneticField(**kwargs)
        field.validate()
        return field

    def configure_geometry(self, **kwargs: Any) -> LineOfSight:
        geometry = LineOfSight(**kwargs)
        geometry.validate()
        return geometry

    def set_boundary_condition(self, **kwargs: Any) -> BoundaryCondition:
        boundary = BoundaryCondition(**kwargs)
        boundary.validate()
        return boundary

    def build_request(
        self,
        *,
        atomic_model: str = HAZEL2_HELIUM_MODEL_ID,
        line: str = "10830",
        wavelength_grid: WavelengthGrid | None = None,
        atmosphere: ChromosphereSlab | None = None,
        magnetic_field: MagneticField | None = None,
        line_of_sight: LineOfSight | None = None,
        boundary_condition: BoundaryCondition | None = None,
        radiation: RadiationAssumptions | None = None,
        numerical: NumericalSettings | None = None,
    ) -> SynthesisRequest:
        request = SynthesisRequest(
            atomic_model=atomic_model,
            line=str(line),
            wavelength_grid=wavelength_grid or WavelengthGrid(),
            atmosphere=atmosphere or ChromosphereSlab(),
            magnetic_field=magnetic_field or MagneticField(),
            line_of_sight=line_of_sight or LineOfSight(),
            boundary_condition=boundary_condition or BoundaryCondition(),
            radiation=radiation or RadiationAssumptions(),
            numerical=numerical or NumericalSettings(),
        )
        request.validate()
        return request

    # ------------------------------------------------------------------
    # Execution and result construction
    # ------------------------------------------------------------------
    def _execute_runner(self, job: dict[str, Any]) -> dict[str, Any]:
        if self.executor is not None:
            raw = self.executor(job)
            if not isinstance(raw, dict):
                raise BackendError("custom runner executor returned a non-dict payload")
            return raw

        with tempfile.TemporaryDirectory(prefix="isef_hazel2_adapter_") as td:
            job_path = Path(td) / "job.json"
            out_path = Path(td) / "result.json"
            with open(job_path, "w", encoding="utf-8") as f:
                json.dump(job, f, ensure_ascii=False, allow_nan=False)
            job_wsl = windows_to_wsl_path(job_path)
            out_wsl = windows_to_wsl_path(out_path)
            try:
                proc = self._run_wsl(["--job", job_wsl, "--output", out_wsl])
            except BackendSynthesisError as exc:
                raise exc
            payload: dict[str, Any] | None = None
            parse_error: str | None = None
            if out_path.exists() and out_path.stat().st_size > 0:
                try:
                    with open(out_path, "r", encoding="utf-8") as f:
                        payload = json.load(f)
                except (OSError, json.JSONDecodeError) as exc:
                    parse_error = f"{type(exc).__name__}: {exc}"
            transport = {
                "return_code": int(proc.returncode),
                "stdout_tail": (proc.stdout or "")[-4000:],
                "stderr_tail": (proc.stderr or "")[-4000:],
            }
            if payload is None or not isinstance(payload, dict):
                detail = (proc.stderr or proc.stdout or "").strip()[-1500:]
                if (
                    proc.returncode in (126, 127)
                    or "No such file" in detail
                    or "not found" in detail
                ):
                    raise BackendUnavailableError(
                        "HAZEL WSL backend is unavailable "
                        f"(exit {proc.returncode}): {detail or 'no error output'}",
                        details={"transport": transport},
                    )
                raise BackendSynthesisError(
                    "HAZEL runner did not produce valid output JSON "
                    f"(exit {proc.returncode}, parse_error={parse_error}): "
                    f"{detail or 'no output'}",
                    details={"transport": transport},
                )
            payload["_transport"] = transport
            return payload

    def _base_backend_dict(self) -> dict[str, Any]:
        return self.info()

    def synthesize(
        self, request: SynthesisRequest | dict[str, Any], *, raise_on_error: bool = True
    ) -> SynthesisResult:
        """Run one HAZEL synthesis and return a standardized result.

        Raises BackendConfigurationError (invalid/unsupported request),
        BackendUnavailableError (WSL/HAZEL cannot be reached), or
        BackendSynthesisError (HAZEL ran and failed / output invalid) when
        raise_on_error is True. With raise_on_error=False, solver/output
        failures are returned as a structured failed result instead.
        """
        if isinstance(request, dict):
            request = SynthesisRequest.from_dict(request)
        if not isinstance(request, SynthesisRequest):
            raise BackendConfigurationError(
                "request must be a SynthesisRequest or a request JSON object"
            )
        request.validate()

        backend_info = self._base_backend_dict()
        model_meta = atomic_model_metadata(request.atomic_model)
        model_meta.update(
            {
                "active_line": request.line,
                "active_transition_index": HAZEL2_SUPPORTED_LINES[request.line],
                "active_transition": next(
                    item
                    for item in model_meta["transitions"]
                    if item["line"] == request.line
                ),
                "hazel_atom_read_by_python_path": False,
            }
        )
        request_dict = request.to_dict()
        request_sha = canonical_json_sha256(request_dict)
        job = {"schema_version": "1.0", "request": request_dict}
        started = time.perf_counter()

        try:
            raw = self._execute_runner(job)
        except BackendUnavailableError:
            raise
        except BackendSynthesisError as exc:
            if raise_on_error:
                raise
            raw = {
                "status": "failed",
                "error_type": "BackendTransportError",
                "error_message": str(exc),
                "traceback": "",
                "warnings": [],
                "logs": [],
                "execution": {"status": "failed", "solver_error_code": 1},
                "_transport": exc.details.get("transport", {}),
            }
        elapsed_total = time.perf_counter() - started
        transport = raw.pop("_transport", {}) if isinstance(raw, dict) else {}
        raw_warnings = list(raw.get("warnings", [])) if isinstance(raw, dict) else []
        raw_logs = list(raw.get("logs", [])) if isinstance(raw, dict) else []

        base_backend = self._public_backend_dict(backend_info)
        grid_dict = {
            "start_nm": float(request.wavelength_grid.start_nm),
            "stop_nm": float(request.wavelength_grid.stop_nm),
            "n_points": int(request.wavelength_grid.n_points),
            "frame": request.wavelength_grid.frame,
        }
        input_config = {
            "request": request_dict,
            "request_sha256": request_sha,
            "hazel_actual_configuration": (
                raw.get("hazel_actual_configuration", {})
                if isinstance(raw, dict)
                else {}
            ),
        }
        provenance = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "adapter_module": "atomic_physics_engine.backends.hazel2",
            "adapter_identifier": ADAPTER_IDENTIFIER,
            "adapter_version": ADAPTER_VERSION,
            "backend_identifier": ADAPTER_IDENTIFIER,
            "request_sha256": request_sha,
            "hazel_version": base_backend.get("software_version"),
            "hazel_source_commit": base_backend.get("source_commit"),
            "hazel_source_url": base_backend.get("source_url"),
            "hazel_license": base_backend.get("license"),
            "install_manifest_sha256": base_backend.get("install_manifest_sha256"),
            "runner_script_sha256": base_backend.get("bridge", {}).get(
                "runner_script_sha256"
            ),
            "atomic_data_registry_used_by_backend": False,
            "atomic_model_relation": model_meta["relation_to_our_atomic_data_registry"],
            "engine_deliverables": {
                "atomic_data_registry": "independent (engine atomic model)",
                "physics_engine": "independent (HAZEL backend adapter does not modify)",
                "output_validation_layer": "atomic_physics_engine.output",
                "backend_adapter": "atomic_physics_engine.backends.hazel2",
            },
        }
        assumptions = {
            "scientific_scope": (
                "Synthetic solar-chromosphere slab calculation using HAZEL 2.0's "
                "built-in Allen solar continuum/CLV radiation tables. This is a "
                "reference-backend benchmark, NOT an observation and NOT a model "
                "of a complete exoplanet transit or exoplanet atmosphere."
            ),
            "radiation_field": (
                "HAZEL built-in Allen solar continuum and centre-to-limb variation "
                "tables at the requested slab height; no arbitrary external "
                "radiation tensors are injected."
            ),
            "stokes_reference_convention": (
                "HAZEL 2.0 / Landi Degl'Innocenti & Landolfi reference system; "
                "Q reference direction set by LOS gamma. No sign or basis "
                "transformation to ISEF EQ-063a is applied; bracket/sign cross-check "
                "is required before quantitative comparison with our engine."
            ),
        }

        if isinstance(raw, dict) and raw.get("status") == "ok":
            wavelength_values = raw.get("wavelength_air_nm", [])
            stokes_values = raw.get("stokes", {})
            values = {
                name: list(stokes_values.get(name, [])) for name in STOKES_COLUMNS
            }
            summary = _stokes_summary(wavelength_values, values)
            raw_exec = raw.get("execution", {})
            result = SynthesisResult(
                schema_version=OUTPUT_SCHEMA_VERSION,
                backend=base_backend,
                atomic_model=model_meta,
                wavelength={
                    "unit": "nm",
                    "frame": "air",
                    "values": wavelength_values,
                    "grid": grid_dict,
                },
                stokes={
                    "columns": list(STOKES_COLUMNS),
                    "units": "dimensionless (normalized relative intensity)",
                    "normalization": raw.get("hazel_actual_configuration", {})
                    .get("spectral_region", {})
                    .get("normalization", "unknown"),
                    "reference_convention": assumptions["stokes_reference_convention"],
                    "eq_063a_sign_basis_mapped": False,
                    "values": values,
                    "summary": summary,
                },
                input_configuration=input_config,
                provenance=provenance,
                warnings=raw_warnings,
                execution={
                    "status": "success",
                    "solver_error_code": raw_exec.get("solver_error_code", 0),
                    "runner_elapsed_s": raw_exec.get("elapsed_s"),
                    "adapter_elapsed_s": float(elapsed_total),
                    "runner_return_code": transport.get("return_code"),
                },
                diagnostics={
                    "runner_logs": raw_logs,
                    "stdout_tail": transport.get("stdout_tail", ""),
                    "stderr_tail": transport.get("stderr_tail", ""),
                    "runner_payload_status": raw.get("status"),
                },
                assumptions=assumptions,
            )
            result.validation = validate_standard_output(result)
            if not result.validation["ok"]:
                issue_text = "; ".join(result.validation["issues"])
                failed = self._failed_result(
                    request=request,
                    backend_info=base_backend,
                    model_meta=model_meta,
                    input_config=input_config,
                    provenance=provenance,
                    assumptions=assumptions,
                    grid_dict=grid_dict,
                    error_type="OutputValidationError",
                    error_message=f"synthesis output failed validation: {issue_text}",
                    traceback="",
                    warnings=raw_warnings,
                    logs=raw_logs,
                    transport=transport,
                    elapsed_total=elapsed_total,
                )
                if raise_on_error:
                    raise BackendSynthesisError(
                        f"HAZEL synthesis output failed validation: {issue_text}",
                        details=failed.to_dict(),
                    )
                return failed
            return result

        error_type = (
            raw.get("error_type", "HazelSynthesisFailure")
            if isinstance(raw, dict)
            else "HazelSynthesisFailure"
        )
        error_message = (
            raw.get("error_message", "HAZEL synthesis failed")
            if isinstance(raw, dict)
            else "HAZEL synthesis failed"
        )
        traceback_text = raw.get("traceback", "") if isinstance(raw, dict) else ""
        failed = self._failed_result(
            request=request,
            backend_info=base_backend,
            model_meta=model_meta,
            input_config=input_config,
            provenance=provenance,
            assumptions=assumptions,
            grid_dict=grid_dict,
            error_type=error_type,
            error_message=error_message,
            traceback=traceback_text,
            warnings=raw_warnings,
            logs=raw_logs,
            transport=transport,
            elapsed_total=elapsed_total,
            raw_execution=raw.get("execution", {}) if isinstance(raw, dict) else {},
        )
        if raise_on_error:
            raise BackendSynthesisError(
                f"HAZEL synthesis failed ({error_type}): {error_message}",
                details=failed.to_dict(),
            )
        return failed

    run_synthesis = synthesize

    def _public_backend_dict(self, info: dict[str, Any]) -> dict[str, Any]:
        return info

    def _failed_result(
        self,
        *,
        request: SynthesisRequest,
        backend_info: dict[str, Any],
        model_meta: dict[str, Any],
        input_config: dict[str, Any],
        provenance: dict[str, Any],
        assumptions: dict[str, Any],
        grid_dict: dict[str, Any],
        error_type: str,
        error_message: str,
        traceback: str,
        warnings: list[str],
        logs: list[str],
        transport: dict[str, Any],
        elapsed_total: float,
        raw_execution: dict[str, Any] | None = None,
    ) -> SynthesisResult:
        result = SynthesisResult(
            schema_version=OUTPUT_SCHEMA_VERSION,
            backend=backend_info,
            atomic_model=model_meta,
            wavelength={
                "unit": "nm",
                "frame": "air",
                "values": [],
                "grid": grid_dict,
            },
            stokes={
                "columns": list(STOKES_COLUMNS),
                "units": "dimensionless (normalized relative intensity)",
                "normalization": "not available (failed synthesis)",
                "reference_convention": assumptions["stokes_reference_convention"],
                "eq_063a_sign_basis_mapped": False,
                "values": {name: [] for name in STOKES_COLUMNS},
                "summary": {},
            },
            input_configuration=input_config,
            provenance=provenance,
            warnings=warnings,
            execution={
                "status": "failed",
                "error_type": error_type,
                "error_message": error_message,
                "solver_error_code": (raw_execution or {}).get("solver_error_code", 1),
                "adapter_elapsed_s": float(elapsed_total),
                "runner_return_code": transport.get("return_code"),
                "runner_elapsed_s": (raw_execution or {}).get("elapsed_s"),
            },
            diagnostics={
                "runner_logs": logs,
                "stdout_tail": transport.get("stdout_tail", ""),
                "stderr_tail": transport.get("stderr_tail", ""),
                "traceback": traceback,
            },
            assumptions=assumptions,
        )
        result.validation = validate_standard_output(result)
        return result

    def retrieve_stokes(
        self, result: SynthesisResult | dict[str, Any]
    ) -> dict[str, np.ndarray]:
        """Return wavelength and Stokes arrays from a standardized result."""
        if isinstance(result, dict):
            result = SynthesisResult.from_dict(result)
        return result.arrays()


def _stokes_summary(
    wavelength_values: list[float], values: dict[str, list[float]]
) -> dict[str, Any]:
    wl = np.asarray(wavelength_values, dtype=float)
    out: dict[str, Any] = {"n_points": int(wl.size)}
    if wl.size:
        out["wavelength_air_nm"] = {
            "min": float(np.min(wl)),
            "max": float(np.max(wl)),
            "step": float(np.median(np.diff(wl))) if wl.size > 1 else None,
        }
    for name in STOKES_COLUMNS:
        arr = np.asarray(values.get(name, []), dtype=float)
        if arr.size:
            out[name] = {
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
                "max_abs": float(np.max(np.abs(arr))),
                "mean": float(np.mean(arr)),
                "rms": float(np.sqrt(np.mean(arr * arr))),
            }
    return out


def load_hazel_backend(**kwargs: Any) -> Hazel2WSLBackend:
    """Construct a HAZEL adapter and verify that the WSL backend is reachable."""
    backend = Hazel2WSLBackend(**kwargs)
    backend.probe()
    return backend
