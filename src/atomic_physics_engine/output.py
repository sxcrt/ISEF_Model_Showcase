"""Standardized synthesis output and validation layer (ISEF engine).

This module is backend-independent. Any backend adapter (HAZEL 2.0, our own
future density-matrix engine, or another reference code) returns a
`SynthesisResult` with the same schema so that downstream comparisons do not
depend on backend-specific internal objects.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

OUTPUT_SCHEMA_VERSION = "1.0"
STOKES_COLUMNS = ("I", "Q", "U", "V")


def canonical_json_sha256(payload: Any) -> str:
    """Stable SHA-256 of a JSON-serializable payload."""
    text = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def validate_standard_output(result: "SynthesisResult") -> dict[str, Any]:
    """Validate arrays, shapes, finiteness and execution status of a result."""
    checks: dict[str, bool] = {}
    issues: list[str] = []

    status = result.execution.get("status")
    checks["execution_status_present"] = status in {"success", "failed"}
    if status not in {"success", "failed"}:
        issues.append(f"unexpected execution status: {status!r}")

    columns = tuple(result.stokes.get("columns", []))
    checks["stokes_columns"] = columns == STOKES_COLUMNS
    if not checks["stokes_columns"]:
        issues.append(f"stokes columns must be {STOKES_COLUMNS}, got {columns}")

    wl_values = result.wavelength.get("values", [])
    stokes_values = result.stokes.get("values", {})
    try:
        wl = np.asarray(wl_values, dtype=float)
    except (TypeError, ValueError):
        wl = np.asarray([], dtype=float)
        checks["wavelength_numeric"] = False
        issues.append("wavelength values are not numeric")
    else:
        checks["wavelength_numeric"] = True

    arrays: dict[str, np.ndarray] = {}
    for name in STOKES_COLUMNS:
        try:
            arrays[name] = np.asarray(stokes_values.get(name, []), dtype=float)
        except (TypeError, ValueError):
            arrays[name] = np.asarray([], dtype=float)
            issues.append(f"Stokes {name} values are not numeric")

    if status == "success":
        n = wl.size
        checks["n_points_at_least_two"] = n >= 2
        if n < 2:
            issues.append(f"wavelength grid needs at least 2 points, got {n}")
        checks["shapes_match"] = n > 0 and all(
            arrays[name].shape == (n,) for name in STOKES_COLUMNS
        )
        if not checks["shapes_match"]:
            issues.append(
                "Stokes arrays and wavelength array have inconsistent lengths"
            )
        checks["wavelength_monotonic"] = bool(n >= 2 and np.all(np.diff(wl) > 0.0))
        if not checks["wavelength_monotonic"]:
            issues.append("wavelength array is not strictly increasing")
        checks["wavelength_finite"] = bool(n > 0 and np.all(np.isfinite(wl)))
        if not checks["wavelength_finite"]:
            issues.append("wavelength array contains non-finite values")
        checks["stokes_finite"] = bool(
            n > 0
            and all(arrays[name].shape == (n,) for name in STOKES_COLUMNS)
            and all(np.all(np.isfinite(arrays[name])) for name in STOKES_COLUMNS)
        )
        if not checks["stokes_finite"]:
            issues.append("Stokes arrays contain non-finite values")
        checks["units_recorded"] = bool(
            result.wavelength.get("unit") and result.stokes.get("units")
        )
        if not checks["units_recorded"]:
            issues.append("wavelength/stokes units are not recorded")
    else:
        checks["failed_payload_has_no_success_claim"] = True
        if not result.execution.get("error_type"):
            issues.append("failed execution does not record error_type")

    ok = all(checks.values()) and not issues
    if status != "success":
        ok = False
    return {"ok": bool(ok), "checks": checks, "issues": issues}


@dataclass
class SynthesisResult:
    """Backend-independent standardized synthesis result."""

    backend: dict[str, Any]
    atomic_model: dict[str, Any]
    wavelength: dict[str, Any]
    stokes: dict[str, Any]
    input_configuration: dict[str, Any]
    provenance: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    execution: dict[str, Any] = field(default_factory=dict)
    validation: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    assumptions: dict[str, Any] = field(default_factory=dict)
    schema_version: str = OUTPUT_SCHEMA_VERSION

    def arrays(self) -> dict[str, np.ndarray]:
        """Return wavelength and Stokes arrays as numpy arrays."""
        out = {
            "wavelength": np.asarray(
                self.wavelength.get("values", []), dtype=float
            ).copy()
        }
        values = self.stokes.get("values", {})
        for name in STOKES_COLUMNS:
            out[name] = np.asarray(values.get(name, []), dtype=float).copy()
        return out

    @property
    def wavelength_nm(self) -> np.ndarray:
        return np.asarray(self.wavelength.get("values", []), dtype=float)

    @property
    def is_success(self) -> bool:
        return self.execution.get("status") == "success" and bool(
            self.validation.get("ok", False)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "backend": self.backend,
            "atomic_model": self.atomic_model,
            "wavelength": self.wavelength,
            "stokes": self.stokes,
            "input_configuration": self.input_configuration,
            "provenance": self.provenance,
            "warnings": list(self.warnings),
            "execution": self.execution,
            "validation": self.validation,
            "diagnostics": self.diagnostics,
            "assumptions": self.assumptions,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SynthesisResult":
        required = [
            "backend",
            "atomic_model",
            "wavelength",
            "stokes",
            "input_configuration",
            "provenance",
        ]
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError(f"SynthesisResult missing required keys: {missing}")
        return cls(
            schema_version=data.get("schema_version", OUTPUT_SCHEMA_VERSION),
            backend=dict(data["backend"]),
            atomic_model=dict(data["atomic_model"]),
            wavelength=dict(data["wavelength"]),
            stokes=dict(data["stokes"]),
            input_configuration=dict(data["input_configuration"]),
            provenance=dict(data["provenance"]),
            warnings=list(data.get("warnings", [])),
            execution=dict(data.get("execution", {})),
            validation=dict(data.get("validation", {})),
            diagnostics=dict(data.get("diagnostics", {})),
            assumptions=dict(data.get("assumptions", {})),
        )

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "SynthesisResult":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        result = cls.from_dict(data)
        result.validation = validate_standard_output(result)
        return result

    def save_hdf5(self, path: str | Path) -> Path:
        """Save arrays + JSON metadata to a compact HDF5 file (no array duplication)."""
        try:
            import h5py
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("h5py is required for HDF5 output") from exc
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        wl = np.asarray(self.wavelength.get("values", []), dtype=float)
        arrays = self.arrays()
        metadata = self.to_dict()
        # Remove large array values from the metadata copy; datasets hold them once.
        metadata = json.loads(json.dumps(metadata, allow_nan=False))
        metadata["wavelength"]["values"] = []
        for name in STOKES_COLUMNS:
            metadata["stokes"]["values"][name] = []
        with h5py.File(target, "w") as h5:
            h5.attrs["schema_version"] = str(self.schema_version)
            h5.attrs["metadata_json"] = json.dumps(
                metadata, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            )
            h5.attrs["backend_identifier"] = str(self.backend.get("identifier", ""))
            h5.attrs["wavelength_unit"] = str(self.wavelength.get("unit", "nm"))
            h5.attrs["wavelength_frame"] = str(self.wavelength.get("frame", ""))
            h5.attrs["stokes_units"] = str(self.stokes.get("units", ""))
            h5.attrs["stokes_columns"] = ",".join(STOKES_COLUMNS)
            h5.create_dataset("wavelength_nm", data=wl, compression="gzip")
            g = h5.create_group("stokes")
            for name in STOKES_COLUMNS:
                g.create_dataset(name, data=arrays[name], compression="gzip")
        return target

    @classmethod
    def load_hdf5(cls, path: str | Path) -> "SynthesisResult":
        """Load a result written by :meth:`save_hdf5` and validate it."""
        try:
            import h5py
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("h5py is required for HDF5 output") from exc
        with h5py.File(Path(path), "r") as h5:
            metadata = json.loads(str(h5.attrs["metadata_json"]))
            wl = np.asarray(h5["wavelength_nm"][:], dtype=float).tolist()
            values = {
                name: np.asarray(h5["stokes"][name][:], dtype=float).tolist()
                for name in STOKES_COLUMNS
            }
        metadata["wavelength"]["values"] = wl
        metadata["stokes"]["values"] = values
        result = cls.from_dict(metadata)
        result.validation = validate_standard_output(result)
        return result
