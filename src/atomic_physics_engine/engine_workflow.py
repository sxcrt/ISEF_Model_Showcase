"""Integrated engine workflow and remote-compatible batch execution.

This module is the single documented end-to-end interface connecting the
atomic model and registry, radiation tensors / density-matrix SEE /
atomic alignment, magnetic/collision stage Hanle + Zeeman + explicit collisions, polarized-synthesis stage
polarized line coefficients / propagation matrix / homogeneous-slab Stokes
transfer, the HAZEL backend adapter HAZEL reference-backend boundary and validation output.

Pipeline implemented by :func:`run_engine`:

1. Load the unmodified He I 10830 NIST M2-A atomic model through ``load_model``.
2. Build an explicit ``RadiationField`` (no hidden solar/Allen default).
3. Build an explicit ``CollisionModel`` (``none`` or user-supplied flagged rates).
4. Call ``calculate_magnetic_interaction`` ONCE for the full SEE, Hanle
   diagnostics and exact field-dressed Zeeman diagnostics.
5. Reuse that same magnetic/SEE result in ``synthesize_polarized_spectrum`` so
   Hanle/Zeeman/SEE is never solved a second time, compute field-dressed
   polarized emission/absorption/propagation coefficients and solve the
   homogeneous-slab Stokes transfer.
6. Return a standardized ``SynthesisResult`` plus integration diagnostics,
   provenance, warnings and explicit limitations.

The implementation is still a homogeneous single-slab local atomic model, not
a complete planetary transit/3D atmosphere/LOS/inversion model.  Missing
inputs are reported with the calculations they affect; no scientific value is
fabricated.  Batch execution (``run_batch``/``run_batch_file``) writes one
structured JSON plus HDF5 Stokes result per job and a batch manifest.  It has
no cloud/GitHub dependency and can run unchanged on a future remote worker
that has the same package and input files.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
from typing import Any, Mapping, Sequence

import numpy as np

from .atomic_system import HeIAtomicSystem
from .collisions import (
    AlignmentTransferRate,
    CollisionModel,
    DepolarizationRate,
    LevelTransferRate,
    build_depolarization_model,
)
from .coordinates import Frame
from .errors import ValidationError
from .he_i import load_model
from .line_profiles import LineProfileSpec
from .magnetic_interactions import (
    MagneticFieldSpec,
    calculate_magnetic_interaction,
)
from .output import SynthesisResult, canonical_json_sha256
from .radiation_field import (
    DirectionalComponent,
    IsotropicBackground,
    LimbDarkening,
    RadiationField,
    Spectrum,
)
from .statistical_equilibrium import (
    SEESolverSettings,
    weighted_transition_frequency,
)
from .stokes_synthesis import (
    OUR_SYNTHESIS_VERSION,
    SlabGeometry,
    synthesize_polarized_spectrum,
)

ENGINE_WORKFLOW_SCHEMA_VERSION = "1.0"
ENGINE_VERSION = "1.0.0"
ENGINE_BUILD_DATE = "2026-12-24"

# Read-only reference backend metadata used for provenance; never invoked by
# this workflow.  Our workflow results explicitly record hazel_used=False.
HAZEL_REFERENCE_METADATA = {
    "name": "HAZEL 2.0 (aasensio/hazel2)",
    "software_version": "1.1.0",
    "source_commit": "1638c35f2844ae26e95d51c3a18aeab7bc1c65d8",
    "license": "MIT",
    "integration_mode": "replaceable read-only reference backend in isolated WSL2 venv",
    "source_modified": False,
}

_REQUIRED_INPUTS: dict[str, dict[str, Any]] = {
    "radiation_field": {
        "description": "explicit unpolarized RadiationField specification",
        "affected_calculations": [
            "radiation tensors",
            "statistical-equilibrium radiative pumping",
            "atomic alignment",
            "Hanle diagnostics",
            "polarized emission/absorption coefficients",
            "Stokes synthesis",
        ],
    },
    "magnetic_field_T": {
        "description": "explicit uniform magnetic-field 3-vector in the field frame",
        "affected_calculations": [
            "magnetic Hamiltonian",
            "field-dressed atomic eigenstates",
            "Hanle response",
            "Zeeman components",
            "polarized line coefficients",
            "Stokes synthesis",
        ],
    },
    "wavelength_grid_nm": {
        "description": "explicit wavelength grid (values or start/stop/n_points)",
        "affected_calculations": ["line-profile evaluation", "Stokes synthesis"],
    },
    "line_of_sight_world": {
        "description": "explicit line-of-sight unit direction in world coordinates",
        "affected_calculations": [
            "observer sky frame",
            "polarized line coefficients",
            "Stokes synthesis",
        ],
    },
    "line_profile": {
        "description": "explicit line profile specification (width and broadening options)",
        "affected_calculations": [
            "line profiles",
            "polarized emission/absorption coefficients",
            "Stokes synthesis",
        ],
    },
    "slab": {
        "description": "explicit homogeneous slab geometry (number density + length or tau)",
        "affected_calculations": [
            "propagation matrix",
            "homogeneous-slab Stokes transfer",
        ],
    },
    "boundary_stokes": {
        "description": "explicit incident boundary Stokes [I,Q,U,V]",
        "affected_calculations": ["homogeneous-slab Stokes transfer"],
    },
    "collisions": {
        "description": "explicit collision configuration ('none' or flagged user rates)",
        "affected_calculations": [
            "collision model",
            "SEE collisional relaxation/transfer terms",
            "collision diagnostics and Hanle depolarization by collisions",
        ],
    },
}


def project_root() -> Path:
    """Repository root directory."""
    return Path(__file__).resolve().parents[2]


def _portable_path(path: Path, root: Path) -> str:
    """Return a root-relative POSIX path when possible for portable outputs."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name


def default_atomic_model_path() -> Path:
    return project_root() / "data" / "he_i_10830_atomic_model.json"


def environment_metadata() -> dict[str, Any]:
    """Record the local execution environment without timestamps."""
    versions: dict[str, str | None] = {}
    for name in ("numpy", "scipy", "h5py"):
        try:
            mod = __import__(name)
            versions[name] = str(getattr(mod, "__version__", "unknown"))
        except Exception:  # pragma: no cover - optional diagnostic only
            versions[name] = None
    return {
        "python_version": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "numeric_library_versions": versions,
        "operating_environment": "local Windows project .venv (no cloud/GPU configured)",
    }


def _is_present(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, dict)):
        return len(value) > 0
    return True


def check_engine_configuration(
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Preflight check that reports missing required inputs and affected stages.

    No values are filled in.  A missing input is mapped to every calculation
    that cannot be trusted or cannot run without it, so callers can audit
    partial configurations without forcing a successful run.
    """
    if not isinstance(config, Mapping):
        return {
            "complete": False,
            "schema_version": ENGINE_WORKFLOW_SCHEMA_VERSION,
            "missing_required_inputs": [
                {
                    "key": "<configuration>",
                    "description": "configuration must be a JSON object/mapping",
                    "affected_calculations": ["all calculations"],
                }
            ],
            "invalid_inputs": [],
            "affected_calculations": ["all calculations"],
        }
    missing: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    affected: list[str] = []
    for key, spec in _REQUIRED_INPUTS.items():
        if key not in config or not _is_present(config.get(key)):
            missing.append(
                {
                    "key": key,
                    "description": spec["description"],
                    "affected_calculations": list(spec["affected_calculations"]),
                }
            )
            for item in spec["affected_calculations"]:
                if item not in affected:
                    affected.append(item)
    collisions = config.get("collisions")
    if isinstance(collisions, Mapping):
        mode = collisions.get("mode")
        if mode not in {"none", "explicit_rates"}:
            invalid.append(
                {
                    "key": "collisions.mode",
                    "message": "must be explicitly 'none' or 'explicit_rates'",
                    "affected_calculations": [
                        "collision model",
                        "SEE collisional terms",
                    ],
                }
            )
    magnetic = config.get("magnetic_field_T")
    if _is_present(magnetic):
        arr = np.asarray(magnetic, dtype=float).reshape(-1)
        if arr.shape != (3,) or not np.all(np.isfinite(arr)):
            invalid.append(
                {
                    "key": "magnetic_field_T",
                    "message": "must be a finite 3-vector",
                    "affected_calculations": [
                        "magnetic Hamiltonian",
                        "Stokes synthesis",
                    ],
                }
            )
    los = config.get("line_of_sight_world")
    if _is_present(los):
        arr = np.asarray(los, dtype=float).reshape(-1)
        if (
            arr.shape != (3,)
            or not np.all(np.isfinite(arr))
            or np.linalg.norm(arr) == 0.0
        ):
            invalid.append(
                {
                    "key": "line_of_sight_world",
                    "message": "must be a finite nonzero 3-vector",
                    "affected_calculations": ["observer frame", "Stokes synthesis"],
                }
            )
    return {
        "schema_version": ENGINE_WORKFLOW_SCHEMA_VERSION,
        "complete": bool(not missing and not invalid),
        "missing_required_inputs": missing,
        "invalid_inputs": invalid,
        "affected_calculations": affected
        + sorted(
            {
                stage
                for item in invalid
                for stage in item.get("affected_calculations", [])
                if stage not in affected
            }
        ),
    }


def _build_spectrum(cfg: Mapping[str, Any]) -> Spectrum:
    c = dict(cfg)
    kind = c.pop("type", None)
    provenance = c.pop("provenance", None)
    if kind == "constant_occupation":
        return Spectrum.constant_occupation(
            float(c["occupation"]),
            provenance=provenance or "explicit constant unpolarized occupation",
        )
    if kind == "constant_intensity":
        return Spectrum.constant_intensity(
            float(c["intensity"]),
            provenance=provenance or "explicit constant specific intensity",
        )
    if kind == "blackbody":
        return Spectrum.blackbody(
            float(c["temperature_K"]),
            dilution=float(c.get("dilution", 1.0)),
            provenance=provenance,
        )
    if kind == "tabulated_intensity":
        return Spectrum.from_intensity(
            c["frequency_hz"],
            c["intensity"],
            provenance=provenance or "user supplied tabulated specific intensity",
        )
    if kind == "tabulated_occupation":
        return Spectrum.from_occupation(
            c["frequency_hz"],
            c["occupation"],
            provenance=provenance or "user supplied tabulated occupation",
        )
    raise ValidationError(
        "spectrum.type must be one of constant_occupation, constant_intensity, "
        "blackbody, tabulated_intensity, tabulated_occupation"
    )


def _build_limb_darkening(cfg: Mapping[str, Any] | None) -> LimbDarkening | None:
    if cfg is None:
        return None
    c = dict(cfg)
    kind = c.pop("type", None)
    provenance = c.pop("provenance", None)
    if kind == "uniform":
        return LimbDarkening.uniform()
    if kind == "linear":
        return LimbDarkening.linear(float(c["u"]), provenance=provenance)
    if kind == "quadratic":
        return LimbDarkening.quadratic(
            float(c["u1"]), float(c["u2"]), provenance=provenance
        )
    if kind == "polynomial":
        return LimbDarkening.polynomial(c["coefficients"], provenance=provenance)
    raise ValidationError(
        "limb_darkening.type must be uniform, linear, quadratic or polynomial"
    )


def build_radiation_field(cfg: Mapping[str, Any]) -> RadiationField:
    """Build a RadiationField from a validated explicit JSON configuration."""
    c = dict(cfg)
    kind = c.pop("type", None)
    label = str(c.pop("label", f"explicit_{kind}_radiation_field"))
    provenance = dict(c.pop("provenance", {}) or {})
    provenance.setdefault(
        "source",
        "explicit user-supplied radiation-field configuration; not an observation",
    )
    frame = c.pop("frame", None)
    frame_obj = (
        Frame.from_euler_zyz(
            "radiation",
            float(frame["alpha_rad"]),
            float(frame["beta_rad"]),
            float(frame["gamma_rad"]),
        )
        if isinstance(frame, Mapping)
        else None
    )
    if kind == "uniform_isotropic":
        return RadiationField.uniform_isotropic(
            _build_spectrum(c["spectrum"]),
            frame=frame_obj,
            label=label,
            provenance=provenance,
        )
    if kind == "collimated_beam":
        kwargs: dict[str, Any] = {}
        if "dilution" in c:
            kwargs["dilution"] = float(c["dilution"])
        if "solid_angle_sr" in c:
            kwargs["solid_angle_sr"] = float(c["solid_angle_sr"])
        return RadiationField.collimated_beam(
            c["direction"],
            _build_spectrum(c["spectrum"]),
            frame=frame_obj,
            label=label,
            provenance=provenance,
            **kwargs,
        )
    if kind == "stellar_disk":
        alpha = c.get("angular_radius_rad")
        if alpha is None and "angular_radius_deg" in c:
            alpha = math.radians(float(c["angular_radius_deg"]))
        if alpha is None:
            raise ValidationError(
                "stellar_disk requires angular_radius_rad or angular_radius_deg"
            )
        return RadiationField.stellar_disk(
            c["center_direction"],
            float(alpha),
            _build_spectrum(c["spectrum"]) if c.get("spectrum") is not None else None,
            limb_darkening=_build_limb_darkening(c.get("limb_darkening")),
            frame=frame_obj,
            n_mu=int(c.get("n_mu", 24)),
            n_phi=int(c.get("n_phi", 32)),
            label=label,
            provenance=provenance,
        )
    if kind == "uniform_hemisphere":
        return RadiationField.uniform_hemisphere(
            c["axis_direction"],
            _build_spectrum(c["spectrum"]),
            frame=frame_obj,
            n_mu=int(c.get("n_mu", 16)),
            n_phi=int(c.get("n_phi", 16)),
            label=label,
            provenance=provenance,
        )
    if kind == "from_components":
        components = []
        if "components" in c:
            for i, comp in enumerate(c["components"]):
                cc = dict(comp)
                components.append(
                    DirectionalComponent(
                        np.asarray(cc["direction"], dtype=float),
                        float(cc["solid_angle_sr"]),
                        _build_spectrum(cc["spectrum"]),
                        label=str(cc.get("label", f"component_{i}")),
                        provenance=str(
                            cc.get(
                                "provenance",
                                "explicit directional component; not an observation",
                            )
                        ),
                    )
                )
        # RadiationField.from_components takes isotropic backgrounds separately.
        backgrounds = [
            IsotropicBackground(
                _build_spectrum(bg["spectrum"]),
                label=str(bg.get("label", f"isotropic_background_{i}")),
                provenance=str(bg.get("provenance", "explicit isotropic background")),
            )
            for i, bg in enumerate(c.get("isotropic_backgrounds", []))
        ]
        return RadiationField.from_components(
            components,
            isotropic_backgrounds=backgrounds,
            frame=frame_obj,
            label=label,
            provenance=provenance,
        )
    if kind == "precomputed_tensors":
        freqs = np.asarray(c["frequencies_hz"], dtype=float)
        raw = c["J_tensors"]
        J: dict[tuple[int, int], np.ndarray] = {}
        if isinstance(raw, Mapping):
            for key, value in raw.items():
                if isinstance(key, str):
                    k_text, q_text = key.replace("(", "").replace(")", "").split(",")
                    K, Q = int(k_text), int(q_text)
                else:  # pragma: no cover - defensive
                    K, Q = int(key[0]), int(key[1])
                if isinstance(value, Mapping):
                    vals = np.asarray(value["real"], dtype=float) + 1j * np.asarray(
                        value.get("imag", np.zeros_like(value["real"])), dtype=float
                    )
                else:
                    vals = np.asarray(value, dtype=complex)
                J[(K, Q)] = vals
        elif isinstance(raw, Sequence):
            for item in raw:
                K, Q = int(item["K"]), int(item["Q"])
                vals = np.asarray(item["real"], dtype=float) + 1j * np.asarray(
                    item.get("imag", np.zeros_like(item["real"])), dtype=float
                )
                J[(K, Q)] = vals
        else:
            raise ValidationError("precomputed_tensors requires J_tensors object/list")
        return RadiationField.from_precomputed_tensors(
            freqs,
            J,
            frame=frame_obj,
            label=label,
            provenance=str(
                provenance.get(
                    "source",
                    "explicit precomputed radiation tensor table; not an observation",
                )
            ),
        )
    raise ValidationError(
        "radiation_field.type must be one of uniform_isotropic, collimated_beam, "
        "stellar_disk, uniform_hemisphere, from_components, precomputed_tensors"
    )


def _build_process(item: Mapping[str, Any]) -> Any:
    p = dict(item)
    kind = p.pop("type", "depolarization")
    quality = p.get("quality", "user_supplied")
    source = p.get("source", "explicit user-supplied collision rate")
    assumptions = tuple(p.get("assumptions", ())) or ()
    if kind == "depolarization":
        return DepolarizationRate(
            process_id=str(
                p.get("process_id", f"depol_{p.get('term_key')}_{p.get('K')}")
            ),
            term_key=p["term_key"],
            J=float(p["J"]) if p.get("J") is not None else None,
            K=int(p["K"]) if p.get("K") is not None else None,
            rate_s_inv=float(p["rate_s_inv"]),
            quality=quality,
            source=source,
            assumptions=assumptions,
            rank_independent_approximation=bool(
                p.get("rank_independent_approximation", False)
            ),
            perturber=p.get("perturber"),
            density_m3=p.get("density_m3"),
        )
    if kind == "level_transfer":
        return LevelTransferRate(
            process_id=str(p["process_id"]),
            source_term_key=p["source_term_key"],
            source_J=float(p["source_J"]),
            target_term_key=p.get("target_term_key"),
            target_J=float(p["target_J"]) if p.get("target_J") is not None else None,
            rate_s_inv=float(p["rate_s_inv"]),
            category=str(p.get("category", "level_transfer")),
            quality=quality,
            source=source,
            assumptions=assumptions,
        )
    if kind == "alignment_transfer":
        return AlignmentTransferRate(
            process_id=str(p["process_id"]),
            source_term_key=p["source_term_key"],
            source_J1=float(p["source_J1"]),
            source_J2=float(p["source_J2"]),
            target_term_key=p["target_term_key"],
            target_J1=float(p["target_J1"]),
            target_J2=float(p["target_J2"]),
            K=int(p["K"]),
            rate_s_inv=float(p["rate_s_inv"]),
            quality=quality,
            source=source,
            assumptions=assumptions,
        )
    raise ValidationError(
        "collision process type must be depolarization, level_transfer or alignment_transfer"
    )


def build_collision_model(cfg: Mapping[str, Any]) -> CollisionModel | None:
    """Build an explicit collision model (or ``None`` for collision-free)."""
    c = dict(cfg)
    mode = c.get("mode")
    if mode == "none":
        return None
    if mode != "explicit_rates":
        raise ValidationError("collisions.mode must be 'none' or 'explicit_rates'")
    allow_partial = bool(c.get("allow_partial", True))
    allow_order = bool(c.get("allow_order_of_magnitude", False))
    allow_sens = bool(c.get("allow_sensitivity_assumed", True))
    allow_rank = bool(c.get("allow_rank_independent_approximation", False))
    partial_note = str(
        c.get(
            "partial_scope_note",
            "explicit user-supplied partial collision model; missing rates remain flagged",
        )
    )
    quality = str(c.get("quality", "sensitivity_assumed"))
    source = str(c.get("source", "explicit user-supplied collision rate"))
    assumptions = tuple(c.get("assumptions", ()))
    if "processes" in c:
        processes = tuple(_build_process(item) for item in c["processes"])
        return CollisionModel(
            processes=processes,
            model_id=str(c.get("model_id", "explicit_collision_model")),
            allow_partial=allow_partial,
            allow_order_of_magnitude=allow_order,
            allow_sensitivity_assumed=allow_sens,
            allow_rank_independent_approximation=allow_rank,
            partial_scope_note=partial_note,
            temperature_K=(
                float(c["temperature_K"])
                if c.get("temperature_K") is not None
                else None
            ),
        )
    raw_rates = c.get("rates")
    if not raw_rates:
        raise ValidationError(
            "collisions.mode='explicit_rates' requires non-empty 'rates' or 'processes'"
        )
    rank_rates: dict[tuple[str, float, int], float] = {}
    for item in raw_rates:
        key = (str(item["term_key"]), float(item["J"]), int(item["K"]))
        rank_rates[key] = float(item["rate_s_inv"])
    return build_depolarization_model(
        rank_rates,
        quality=quality,
        source=source,
        allow_partial=allow_partial,
        allow_order_of_magnitude=allow_order,
        allow_sensitivity_assumed=allow_sens,
        rank_independent_approximation=allow_rank,
        partial_scope_note=partial_note,
        assumptions=assumptions,
    )


def _wavelength_values(cfg: Mapping[str, Any]) -> list[float]:
    if "values" in cfg and cfg["values"] is not None:
        return [float(v) for v in cfg["values"]]
    for key in ("start_nm", "stop_nm", "n_points"):
        if key not in cfg:
            raise ValidationError(
                "wavelength_grid_nm requires either 'values' or start_nm/stop_nm/n_points"
            )
    n = int(cfg["n_points"])
    if n < 2:
        raise ValidationError("wavelength_grid_nm.n_points must be >= 2")
    return [
        float(v) for v in np.linspace(float(cfg["start_nm"]), float(cfg["stop_nm"]), n)
    ]


def _radiation_summary(
    radiation: RadiationField, system: HeIAtomicSystem
) -> dict[str, Any]:
    nu_ref = weighted_transition_frequency(system)
    tensors = radiation.tensors_at(nu_ref)
    runtime = radiation.describe()
    return {
        "label": radiation.label,
        "description": runtime,
        "provenance": dict(radiation.provenance),
        "reference_frequency_hz": float(nu_ref),
        "nbar": float(tensors.nbar),
        "mean_intensity_J00": float(tensors.mean_intensity_J00),
        "anisotropy_ratio": float(tensors.anisotropy_ratio),
        "is_axisymmetric_about_z": bool(tensors.is_axisymmetric_about_z()),
        "hermiticity_error": float(tensors.hermiticity_error()),
        "tensor_components": {
            f"K{K}_Q{Q}": {
                "real": float(np.real(val)),
                "imag": float(np.imag(val)),
            }
            for (K, Q), val in sorted(tensors.J.items())
        },
    }


@dataclass
class EngineRunResult:
    """Integrated calculation result: standardized synthesis + audit context."""

    schema_version: str
    engine_version: str
    engine_build_date: str
    calculation_id: str
    status: str
    input_configuration: dict[str, Any]
    configuration_preflight: dict[str, Any]
    configuration_sha256: str
    atomic_model: dict[str, Any]
    radiation_summary: dict[str, Any]
    component_results: dict[str, Any]
    synthesis_result: SynthesisResult
    provenance: dict[str, Any]
    warnings: list[str]
    missing_parameters: dict[str, Any]
    missing_inputs: list[dict[str, Any]]
    affected_calculations: list[str]
    output_paths: dict[str, str] = field(default_factory=dict)
    limitations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "engine_version": self.engine_version,
            "engine_build_date": self.engine_build_date,
            "calculation_id": self.calculation_id,
            "status": self.status,
            "result_origin": "generated_computational_result",
            "is_observation": False,
            "input_configuration": self.input_configuration,
            "configuration_preflight": self.configuration_preflight,
            "configuration_sha256": self.configuration_sha256,
            "atomic_model": self.atomic_model,
            "radiation_summary": self.radiation_summary,
            "component_results": self.component_results,
            "synthesis_result": self.synthesis_result.to_dict(),
            "provenance": self.provenance,
            "warnings": list(self.warnings),
            "missing_parameters": self.missing_parameters,
            "missing_inputs": list(self.missing_inputs),
            "affected_calculations": list(self.affected_calculations),
            "output_paths": dict(self.output_paths),
            "limitations": list(self.limitations),
        }

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
        return p

    def save_hdf5(self, path: str | Path) -> Path:
        return self.synthesis_result.save_hdf5(path)


def run_engine(
    config: Mapping[str, Any],
    *,
    base_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    output_stem: str = "result",
    write_hdf5: bool = True,
    atomic_system: HeIAtomicSystem | None = None,
) -> EngineRunResult:
    """Execute the complete integrated engine workflow through one documented interface.

    Parameters
    ----------
    config:
        JSON-compatible configuration mapping.  Required keys are reported by
        :func:`check_engine_configuration`.
    base_dir:
        Directory against which ``atomic_model_file`` is resolved (defaults to
        the repository root).
    output_dir:
        Optional directory to automatically persist ``<stem>.json`` and
        ``<stem>.h5``.  Results are still returned if omitted.
    atomic_system:
        Optional preloaded atomic system; otherwise the model file is loaded
        through the atomic model loader with SHA-256 provenance retained.
    """
    preflight = check_engine_configuration(config)
    if not preflight["complete"]:
        missed = ", ".join(
            item["key"]
            for item in preflight["missing_required_inputs"]
            + preflight["invalid_inputs"]
        )
        affected = "; ".join(preflight["affected_calculations"])
        raise ValidationError(
            "incomplete engine configuration; missing/invalid required inputs: "
            f"{missed}. Affected calculations: {affected}"
        )
    cfg = deepcopy(dict(config))
    config_hash = canonical_json_sha256(cfg)
    root = Path(base_dir) if base_dir is not None else project_root()
    model_rel = cfg.get("atomic_model_file")
    model_path = (
        default_atomic_model_path()
        if not model_rel
        else (
            Path(model_rel) if Path(model_rel).is_absolute() else root / Path(model_rel)
        )
    )
    if not model_path.exists():
        raise ValidationError(
            f"atomic_model_file not found: {model_path}; affected calculations: all stages"
        )
    model_display_path = _portable_path(model_path, root)
    if atomic_system is None:
        model = load_model(model_path, verify=True)
        system = HeIAtomicSystem.from_he_i_model(
            model, model_source_path=model_display_path
        )
    else:
        system = atomic_system
        model = None

    radiation = build_radiation_field(cfg["radiation_field"])
    collisions = build_collision_model(cfg["collisions"])
    magnetic_field = [float(v) for v in cfg["magnetic_field_T"]]
    field_frame = radiation.frame
    if cfg.get("magnetic_field_frame") is not None:
        ff = cfg["magnetic_field_frame"]
        if isinstance(ff, Mapping) and ff.get("type") == "euler_zyz":
            field_frame = Frame.from_euler_zyz(
                str(ff.get("name", "magnetic_field_input")),
                float(ff["alpha_rad"]),
                float(ff["beta_rad"]),
                float(ff["gamma_rad"]),
            )
        elif isinstance(ff, Mapping) and ff.get("type") == "z_axis":
            field_frame = Frame.from_z_axis(
                str(ff.get("name", "magnetic_field_input")),
                ff["z_axis"],
                ff.get("x_hint", (1.0, 0.0, 0.0)),
            )
        else:
            raise ValidationError("magnetic_field_frame configuration is invalid")
    see_cfg = dict(cfg.get("see_settings", {}) or {})
    if "collision_model" not in see_cfg:
        see_cfg["collision_model"] = "none" if collisions is None else "explicit_rates"
    see_settings = SEESolverSettings(**see_cfg)
    line_profile = LineProfileSpec(**dict(cfg["line_profile"]))
    slab = SlabGeometry(**dict(cfg["slab"]))
    wl_values = _wavelength_values(cfg["wavelength_grid_nm"])
    wavelength_frame = str(cfg["wavelength_grid_nm"].get("frame", "vacuum"))
    los = [float(v) for v in cfg["line_of_sight_world"]]
    north = [float(v) for v in cfg.get("north_hint_world", (0.0, 0.0, 1.0))]
    output_normalization = str(cfg.get("output_normalization", "physical"))
    if output_normalization not in {"physical", "relative_to_boundary_I"}:
        raise ValidationError(
            "output_normalization must be 'physical' or 'relative_to_boundary_I'"
        )
    provenance_extra = dict(cfg.get("provenance_extra", {}) or {})
    provenance_extra.update(
        {
            "engine_version": ENGINE_VERSION,
            "engine_workflow_schema_version": ENGINE_WORKFLOW_SCHEMA_VERSION,
            "calculation_id": str(cfg.get("calculation_id", "engine_calculation")),
            "configuration_sha256": config_hash,
            "execution_environment": environment_metadata(),
            "input_origin": "explicit configuration; generated computational result not an observation",
        }
    )

    # Solve full SEE/Hanle/Zeeman exactly ONCE; synthesis reuses this result.
    combined = calculate_magnetic_interaction(
        radiation,
        atomic_system=system,
        magnetic_field_T=magnetic_field,
        magnetic_field_frame=field_frame,
        collisions=collisions,
        settings=see_settings,
        line_of_sight_world=los,
        north_hint_world=north,
        compute_zeeman=True,
        doppler_width_km_s=line_profile.doppler_velocity_m_s / 1000.0,
    )
    synthesis = synthesize_polarized_spectrum(
        radiation_field=radiation,
        magnetic_field_T=magnetic_field,
        magnetic_field_frame=field_frame,
        wavelength_grid_nm=wl_values,
        wavelength_frame=wavelength_frame,
        line_of_sight_world=los,
        north_hint_world=north,
        line_profile=line_profile,
        slab=slab,
        boundary_stokes=cfg["boundary_stokes"],
        atomic_system=system,
        collisions=collisions,
        see_settings=see_settings,
        output_normalization=output_normalization,
        compute_zeeman_diagnostics=True,
        provenance_extra=provenance_extra,
        synthetic_fixture_note=cfg.get("synthetic_fixture_note"),
        precomputed_magnetic_result=combined,
    )

    # Compact integrated component summaries.  All numerical arrays are
    # carried once in the standardized synthesis result, not duplicated here.
    zeeman_dict = (
        None if combined.zeeman_result is None else combined.zeeman_result.to_dict()
    )
    zeeman_summary = None
    if combined.zeeman_result is not None:
        zeeman_summary = {
            "field_T": combined.zeeman_result.field_T,
            "field_G": combined.zeeman_result.field_G,
            "component_count": len(combined.zeeman_result.components),
            "components": combined.zeeman_result.components,
            "diagnostics": {
                k: v
                for k, v in combined.zeeman_result.diagnostics.items()
                if k != "field_dressed_terms"
            },
            "warnings": list(combined.zeeman_result.warnings),
        }
    see = combined.see_result
    component_results = {
        "atomic_data_registry": {
            "loader": "atomic_physics_engine.he_i.load_model",
            "model_id": system.model_id,
            "mode": system.mode,
            "model_source_path": system.model_source_path,
            "model_sha256": synthesis.atomic_model.get("model_sha256"),
            "registered_parameters_status": (
                None
                if model is None
                else model.validate_completeness().get("status_counts")
            ),
            "missing_parameter_names": list(system.missing_parameter_names),
        },
        "atomic_model_and_magnetic_hamiltonian": {
            "field_dressed_eigenvalues": {
                "lower": system.field_dressed_eigenvalues(
                    "lower", float(np.linalg.norm(magnetic_field))
                ),
                "upper": system.field_dressed_eigenvalues(
                    "upper", float(np.linalg.norm(magnetic_field))
                ),
            },
            "g_factor_consistency_check": system.g_factor_consistency_check(1e-4),
            "double_counting_guard": combined.diagnostics.get("double_counting_guard"),
            "single_field_used_once": True,
            "precomputed_magnetic_result_reused_by_synthesis": bool(
                synthesis.provenance.get("precomputed_magnetic_result_reused")
            ),
        },
        "radiation_field_tensors": _radiation_summary(radiation, system),
        "statistical_equilibrium_density_matrix": {
            "solver_diagnostics": {
                key: see.solver_diagnostics.get(key)
                for key in (
                    "method",
                    "linear_system_dimension",
                    "lower_block_dimension",
                    "upper_block_dimension",
                    "condition_number",
                    "rank_estimate",
                    "nullity_estimate",
                    "relative_linear_residual",
                    "residual_scaled_inf",
                    "trace_error",
                    "hermiticity_error_lower",
                    "hermiticity_error_upper",
                    "min_eigenvalue_lower",
                    "min_eigenvalue_upper",
                    "min_eigenvalue_global",
                    "positivity_ok",
                    "physical_checks_ok",
                    "convergence",
                    "settings",
                )
            },
            "trace_lower": see.trace_lower,
            "trace_upper": see.trace_upper,
            "trace_total": see.trace_total,
            "lower_normalized_populations": see.lower_normalized_populations(),
            "atomic_alignment": see.alignment,
        },
        "hanle_diagnostics": combined.hanle_diagnostics,
        "zeeman_diagnostics": zeeman_summary,
        "collision_summary": combined.collision_summary,
        "polarized_line_coefficients": {
            "coefficient_source": "field-dressed density matrices + SI NIST dipoles",
            "summary": synthesis.diagnostics.get("line_coefficients", {}).get(
                "summary"
            ),
            "diagnostics": synthesis.diagnostics.get("line_coefficients", {}).get(
                "diagnostics"
            ),
            "warnings": synthesis.diagnostics.get("line_coefficients", {}).get(
                "warnings"
            ),
        },
        "propagation_and_stokes_transfer": {
            "propagation_matrix_units": "m^-1",
            "transfer_method": "exact augmented 5x5 matrix exponential (EQ-066a)",
            "transfer_summary": synthesis.diagnostics.get("transfer"),
            "stokes_convention": synthesis.diagnostics.get("stokes_convention"),
            "output_stokes_units": synthesis.stokes.get("units"),
            "output_normalization": output_normalization,
        },
        "hazel_reference_backend": {
            "used_in_this_calculation": False,
            "reference_backend": HAZEL_REFERENCE_METADATA,
            "role": "replaceable read-only independent solar/HAZEL benchmark, never required for our workflow",
        },
        "validation_and_diagnostics": {
            "standardized_output_validation": synthesis.validation,
            "warnings": list(synthesis.warnings),
        },
    }

    limitations = list(synthesis.diagnostics.get("limitations", [])) + [
        "The integrated engine is a homogeneous local slab atomic line synthesis; it is not a planetary transit/3D atmosphere/escape/stellar-disk LOS/inversion model.",
        "Missing measured Lande g, quantitative A/f uncertainties, complete collisional/photoionization/recombination data remain flagged; no imaginary/undocumented inputs are inserted.",
    ]
    provenance = {
        "calculation_date": ENGINE_BUILD_DATE,
        "engine_version": ENGINE_VERSION,
        "engine_workflow_schema_version": ENGINE_WORKFLOW_SCHEMA_VERSION,
        "backend_identifier": synthesis.backend.get("identifier"),
        "synthesis_software_version": OUR_SYNTHESIS_VERSION,
        "configuration_sha256": config_hash,
        "atomic_model_file": model_display_path,
        "atomic_model_sha256": synthesis.atomic_model.get("model_sha256"),
        "atomic_data_sources": (
            None
            if model is None
            else {
                key: model.registry.sources[key]
                for key in sorted(model.registry.sources)
            }
        ),
        "environment": environment_metadata(),
        "hazel_reference_backend": HAZEL_REFERENCE_METADATA,
        "hazel_used_for_this_result": False,
        "assumptions_and_scope": synthesis.assumptions,
        "numerical_methods": synthesis.execution.get("method"),
        "solver_tolerances": synthesis.input_configuration.get("see_settings"),
        "output_files": "see output_paths after optional save",
        "provenance_extra": provenance_extra,
        "deterministic_reproduction": "fixed inputs, static build date, no timestamps",
        "source_modifications": "none (ExoData/frozen snapshot/HAZEL source/Windows .venv untouched)",
    }
    output_paths: dict[str, str] = {}
    calc_id = str(cfg.get("calculation_id", "engine_calculation"))
    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / f"{output_stem}.json"
        h5_path = out_dir / f"{output_stem}.h5"
        output_paths = {
            "result_json": str(json_path),
            "stokes_hdf5": str(h5_path) if write_hdf5 else None,
        }
    result = EngineRunResult(
        schema_version=ENGINE_WORKFLOW_SCHEMA_VERSION,
        engine_version=ENGINE_VERSION,
        engine_build_date=ENGINE_BUILD_DATE,
        calculation_id=calc_id,
        status="success",
        input_configuration=cfg,
        configuration_preflight=preflight,
        configuration_sha256=config_hash,
        atomic_model={
            "identifier": system.model_id,
            "mode": system.mode,
            "system_id": system.system_id,
            "model_file": model_display_path,
            "model_sha256": synthesis.atomic_model.get("model_sha256"),
            "summary": system.summary(),
            "completeness": (None if model is None else model.validate_completeness()),
            "missing_parameter_names": list(system.missing_parameter_names),
        },
        radiation_summary=component_results["radiation_field_tensors"],
        component_results=component_results,
        synthesis_result=synthesis,
        provenance=provenance,
        warnings=list(synthesis.warnings),
        missing_parameters=combined.missing_parameters,
        missing_inputs=[],
        affected_calculations=[],
        output_paths=output_paths,
        limitations=limitations,
    )
    if output_dir is not None:
        if write_hdf5:
            h5_path = Path(output_paths["stokes_hdf5"])
            synthesis.save_hdf5(h5_path)
        result.save_json(output_paths["result_json"])
    return result


def _batch_manifest_normalize(
    manifest: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    base_dir: Path,
) -> tuple[str, list[dict[str, Any]]]:
    if isinstance(manifest, Sequence) and not isinstance(
        manifest, (str, bytes, Mapping)
    ):
        batch_id = "batch"
        jobs = [dict(j) for j in manifest]
    else:
        if not isinstance(manifest, Mapping):
            raise ValidationError("batch manifest must be a mapping or list of jobs")
        batch_id = str(manifest.get("batch_id", "batch"))
        jobs_raw = manifest.get("jobs")
        if not isinstance(jobs_raw, Sequence) or not jobs_raw:
            raise ValidationError("batch manifest requires a non-empty 'jobs' list")
        jobs = [dict(j) for j in jobs_raw]
    normalized: list[dict[str, Any]] = []
    for index, job in enumerate(jobs):
        calculation_id = str(job.get("calculation_id", f"job_{index:03d}"))
        if "configuration" in job and job["configuration"] is not None:
            cfg = deepcopy(dict(job["configuration"]))
            source = "inline_configuration"
        elif job.get("configuration_file"):
            p = Path(job["configuration_file"])
            if not p.is_absolute():
                p = base_dir / p
            if not p.exists():
                raise ValidationError(
                    f"batch job {calculation_id}: configuration_file not found: {p}; "
                    "affected calculations: all stages"
                )
            cfg = json.loads(p.read_text(encoding="utf-8"))
            source = str(p)
        else:
            raise ValidationError(
                f"batch job {calculation_id}: requires inline 'configuration' or 'configuration_file'; "
                "affected calculations: all stages"
            )
        if not isinstance(cfg, Mapping):
            raise ValidationError(
                f"batch job {calculation_id}: configuration must be an object"
            )
        cfg = deepcopy(dict(cfg))
        cfg.setdefault("calculation_id", calculation_id)
        normalized.append(
            {
                "calculation_id": calculation_id,
                "configuration": cfg,
                "configuration_source": source,
                "job_options": {
                    k: v
                    for k, v in job.items()
                    if k
                    not in {"configuration", "configuration_file", "calculation_id"}
                },
            }
        )
    return batch_id, normalized


def run_batch(
    manifest: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    output_dir: str | Path,
    base_dir: str | Path | None = None,
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute a batch of engine configurations and write structured outputs.

    Each job writes ``<calculation_id>/result.json`` and (if the job succeeds)
    ``<calculation_id>/result.h5``.  A top-level ``batch_result.json`` records
    per-job status, paths, configuration hashes, errors and environment
    metadata.  Failed jobs do not stop independent jobs; their errors and the
    affected calculations are recorded.  This interface is file-based and has
    no cloud/GitHub dependency, so a remote worker can run the same batch
    configuration locally.
    """
    root = Path(base_dir) if base_dir is not None else project_root()
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    batch_id, jobs = _batch_manifest_normalize(manifest, root)
    job_records: list[dict[str, Any]] = []
    for job in jobs:
        calc_id = job["calculation_id"]
        cfg = job["configuration"]
        job_dir = out_root / calc_id
        preflight = check_engine_configuration(cfg)
        record: dict[str, Any] = {
            "calculation_id": calc_id,
            "configuration_source": job["configuration_source"],
            "configuration_sha256": canonical_json_sha256(cfg),
            "preflight": preflight,
            "status": "pending",
        }
        if not preflight["complete"]:
            record.update(
                {
                    "status": "missing_inputs",
                    "error_type": "ValidationError",
                    "error_message": "required inputs missing or invalid; no values fabricated",
                    "missing_required_inputs": preflight["missing_required_inputs"],
                    "invalid_inputs": preflight["invalid_inputs"],
                    "affected_calculations": preflight["affected_calculations"],
                    "output_paths": {},
                }
            )
            job_records.append(record)
            continue
        try:
            result = run_engine(
                cfg, base_dir=root, output_dir=job_dir, output_stem="result"
            )
            record.update(
                {
                    "status": "success",
                    "synthesis_status": result.synthesis_result.execution.get("status"),
                    "output_paths": dict(result.output_paths),
                    "result_configuration_sha256": result.configuration_sha256,
                    "warnings_count": len(result.warnings),
                    "warnings": list(result.warnings),
                    "validation_ok": bool(
                        result.synthesis_result.validation.get("ok", False)
                    ),
                    "affected_calculations": [],
                }
            )
        except Exception as exc:  # recorded, never concealed
            record.update(
                {
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "output_paths": {},
                    "affected_calculations": ["calculation failed; see error_message"],
                }
            )
        job_records.append(record)
    batch_result = {
        "schema_version": ENGINE_WORKFLOW_SCHEMA_VERSION,
        "batch_id": batch_id,
        "engine_version": ENGINE_VERSION,
        "engine_build_date": ENGINE_BUILD_DATE,
        "execution_mode": "local_file_based_batch_interface_remote_compatible",
        "environment": environment_metadata(),
        "manifest_path": None if manifest_path is None else str(manifest_path),
        "output_dir": str(out_root),
        "job_count": len(job_records),
        "success_count": sum(1 for r in job_records if r["status"] == "success"),
        "failed_count": sum(1 for r in job_records if r["status"] != "success"),
        "jobs": job_records,
        "provenance": {
            "deterministic_reproduction": "config ordering fixed; no timestamps in outputs",
            "no_cloud_dependency": True,
            "no_github_dependency": True,
            "remote_execution_requirement": "same installed atomic_physics_engine package and input files",
        },
    }
    batch_path = out_root / "batch_result.json"
    batch_result["output_paths"] = {"batch_result_json": str(batch_path)}
    batch_path.write_text(
        json.dumps(batch_result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return batch_result


def run_batch_file(
    manifest_path: str | Path,
    *,
    output_dir: str | Path,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Load a JSON batch manifest from disk and execute :func:`run_batch`."""
    p = Path(manifest_path)
    manifest = json.loads(p.read_text(encoding="utf-8"))
    root = Path(base_dir) if base_dir is not None else project_root()
    return run_batch(manifest, output_dir=output_dir, base_dir=root, manifest_path=p)


__all__ = [
    "ENGINE_BUILD_DATE",
    "ENGINE_VERSION",
    "ENGINE_WORKFLOW_SCHEMA_VERSION",
    "EngineRunResult",
    "HAZEL_REFERENCE_METADATA",
    "build_collision_model",
    "build_radiation_field",
    "check_engine_configuration",
    "default_atomic_model_path",
    "environment_metadata",
    "project_root",
    "run_batch",
    "run_batch_file",
    "run_engine",
]
