"""Our polarized Stokes I/Q/U/V synthesis interface (polarized-synthesis stage).

Pipeline
--------
1. Solve the full density-matrix/magnetic solver's statistical-equilibrium density matrix for the
   explicitly supplied unpolarized radiation field, magnetic field vector and
   optional explicit collision model.  This includes Hanle precession/
   depolarization and exact field-dressed magnetic Hamiltonian effects.
2. Transform the density matrices and SI dipoles into the field-dressed
   eigenbasis and compute polarized emission, absorption, stimulated emission
   and magneto-optical line coefficients on the requested frequency grid
   (`polarized_lines.py`).
3. Build the EQ-065 propagation matrix and integrate the homogeneous single
   slab formal solution EQ-064/EQ-066a by exact augmented matrix exponential
   (`radiative_transfer.py`).
4. Return the standardized backend-independent `SynthesisResult` schema with
   explicit backend identification, units, conventions, provenance, warnings
   and solver diagnostics.

This is an atomic spectral synthesis under homogeneous local conditions.  It
is NOT a complete exoplanet transit or escaping-atmosphere model: no 3D
structure, stellar-disk spatial integration, occultation, impact-parameter/
line-of-sight atmospheric integration, escape, or transit covering fractions
are implemented.  Synthetic configurations are explicitly labelled as such.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .atomic_system import HeIAtomicSystem
from .collisions import CollisionModel
from .constants import PLANCK_CONSTANT, SPEED_OF_LIGHT
from .coordinates import Frame
from .errors import ValidationError
from .line_profiles import LineProfileSpec
from .magnetic_interactions import (
    MagneticFieldSpec,
    calculate_magnetic_interaction,
)
from .output import (
    OUTPUT_SCHEMA_VERSION,
    STOKES_COLUMNS,
    SynthesisResult,
    validate_standard_output,
)
from .polarized_lines import (
    POLARIZED_LINE_SCHEMA_VERSION,
    PolarizedLineCoefficients,
    compute_polarized_line_coefficients,
)
from .radiative_transfer import (
    STOKES_UNIT_NORMALIZED,
    STOKES_UNIT_PHYSICAL,
    build_propagation_matrix,
    solve_homogeneous_slab,
    stokes_convention_manifest,
)
from .radiation_field import RadiationField
from .statistical_equilibrium import SEESolverSettings
from .units import air_to_vacuum_nm, nm_vac_to_hz


SYNTHESIS_CALCULATION_DATE = "2026-12-24"
OUR_SYNTHESIS_BACKEND_ID = "atomic_physics_engine.polarized_synthesis"
OUR_SYNTHESIS_VERSION = "1.0.0"


@dataclass(frozen=True)
class SlabGeometry:
    """Homogeneous single-slab geometry / optical-depth configuration."""

    number_density_m3: float
    length_m: float | None = None
    optical_depth_tau: float | None = None
    optical_depth_reference: str = "max_eta_I"

    def __post_init__(self):
        n = float(self.number_density_m3)
        if not math.isfinite(n) or n <= 0.0:
            raise ValidationError("number_density_m3 must be finite and > 0")
        object.__setattr__(self, "number_density_m3", n)
        if (self.length_m is None) == (self.optical_depth_tau is None):
            raise ValidationError(
                "SlabGeometry requires exactly one of length_m or optical_depth_tau"
            )
        if self.length_m is not None:
            L = float(self.length_m)
            if not math.isfinite(L) or L <= 0.0:
                raise ValidationError("length_m must be finite and > 0")
            object.__setattr__(self, "length_m", L)
        if self.optical_depth_tau is not None:
            tau = float(self.optical_depth_tau)
            if not math.isfinite(tau) or tau <= 0.0:
                raise ValidationError("optical_depth_tau must be finite and > 0")
            object.__setattr__(self, "optical_depth_tau", tau)
        if self.optical_depth_reference != "max_eta_I":
            raise ValidationError(
                "only optical_depth_reference='max_eta_I' is implemented"
            )

    @property
    def mode(self) -> str:
        return "length_m" if self.length_m is not None else "optical_depth_tau"

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "number_density_m3": self.number_density_m3,
            "length_m": self.length_m,
            "optical_depth_tau": self.optical_depth_tau,
            "optical_depth_reference": self.optical_depth_reference,
            "note": (
                "Single homogeneous slab with line-only coefficients; physical length "
                "mode uses length_m directly, while optical_depth_tau mode derives "
                "length_m=tau/max_nu(eta_net_I)."
            ),
        }


def validate_wavelength_grid(
    wavelength_grid_nm: Iterable[float],
    *,
    frame: str = "vacuum",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate wavelength grid and return (wavelength_nm, vacuum_nm, frequency_hz)."""
    wl = np.asarray(list(wavelength_grid_nm), dtype=float).reshape(-1)
    if wl.ndim != 1 or wl.size < 2:
        raise ValidationError("wavelength grid must contain at least 2 points")
    if not np.all(np.isfinite(wl)) or np.any(wl <= 0.0):
        raise ValidationError("wavelength grid values must be finite and > 0")
    if np.any(np.diff(wl) <= 0.0):
        raise ValidationError("wavelength grid must be strictly increasing")
    if frame not in {"vacuum", "air"}:
        raise ValidationError("wavelength frame must be 'vacuum' or 'air'")
    if frame == "vacuum":
        wl_vac = wl.copy()
    else:
        wl_vac = np.asarray(air_to_vacuum_nm(wl), dtype=float)
    nu = np.asarray(nm_vac_to_hz(wl_vac), dtype=float)
    if not np.all(np.isfinite(nu)) or np.any(nu <= 0.0):
        raise ValidationError("derived frequency grid is invalid")
    return wl, wl_vac, nu


def _prepare_boundary(
    boundary_stokes: Any,
    n_freq: int,
) -> np.ndarray:
    """Validate and return boundary Stokes array shape (N,4) ordered [I,Q,U,V]."""
    b = np.asarray(boundary_stokes, dtype=float)
    if b.ndim == 1:
        if b.shape != (4,):
            raise ValidationError("boundary_stokes vector must have length 4 [I,Q,U,V]")
        arr = np.broadcast_to(b.reshape(1, 4), (n_freq, 4)).copy()
    elif b.ndim == 2 and b.shape == (4, n_freq):
        arr = b.T.copy()
    elif b.ndim == 2 and b.shape == (n_freq, 4):
        arr = b.copy()
    else:
        raise ValidationError("boundary_stokes must have shape (4,), (4,N) or (N,4)")
    if not np.all(np.isfinite(arr)):
        raise ValidationError("boundary Stokes contains non-finite values")
    I, Q, U, V = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    if np.any(I < -1e-12):
        raise ValidationError("boundary Stokes I must be non-negative")
    pol = np.sqrt(Q * Q + U * U + V * V)
    tol = 1e-8 * np.maximum(1.0, np.abs(I))
    if np.any(pol > np.abs(I) + tol):
        raise ValidationError("boundary Stokes vector violates I^2 >= Q^2+U^2+V^2")
    return arr


def _stokes_summary(
    wavelength_nm: list[float], values: dict[str, list[float]]
) -> dict[str, Any]:
    wl = np.asarray(wavelength_nm, dtype=float)
    out: dict[str, Any] = {"n_points": int(wl.size)}
    if wl.size:
        out["wavelength_nm"] = {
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


def synthesize_polarized_spectrum(
    *,
    radiation_field: RadiationField,
    magnetic_field_T: Iterable[float],
    wavelength_grid_nm: Iterable[float],
    line_of_sight_world: Iterable[float],
    line_profile: LineProfileSpec,
    slab: SlabGeometry,
    boundary_stokes: Any,
    atomic_system: HeIAtomicSystem | None = None,
    magnetic_field_frame: Frame | None = None,
    collisions: CollisionModel | None = None,
    see_settings: SEESolverSettings | None = None,
    wavelength_frame: str = "vacuum",
    north_hint_world: Iterable[float] = (0.0, 0.0, 1.0),
    output_normalization: str = "physical",
    compute_zeeman_diagnostics: bool = True,
    provenance_extra: dict[str, Any] | None = None,
    synthetic_fixture_note: str | None = None,
    precomputed_magnetic_result: Any | None = None,
) -> SynthesisResult:
    """Synthesize Stokes I,Q,U,V for a homogeneous single slab.

    ``precomputed_magnetic_result`` is an optional already-computed
    ``MagneticCalculationResult`` from ``calculate_magnetic_interaction`` for
    the *same* atomic model, radiation field, collisions, settings and
    magnetic-field vector.  Supplying it lets an integrating caller run the
    SEE/Hanle/Zeeman stage exactly once and reuse it for synthesis instead of
    solving it a second time.  The field vector, world vector and atomic model
    identifiers are validated for consistency; no silent reuse of a different
    physical state is allowed.
    """
    if not isinstance(radiation_field, RadiationField):
        raise ValidationError("radiation_field must be a RadiationField")
    if not isinstance(line_profile, LineProfileSpec):
        raise ValidationError("line_profile must be a LineProfileSpec")
    if not isinstance(slab, SlabGeometry):
        raise ValidationError("slab must be a SlabGeometry")
    if output_normalization not in {"physical", "relative_to_boundary_I"}:
        raise ValidationError(
            "output_normalization must be 'physical' or 'relative_to_boundary_I'"
        )
    system = atomic_system or HeIAtomicSystem.load_default()
    field_frame = magnetic_field_frame or radiation_field.frame
    if not isinstance(field_frame, Frame):
        raise ValidationError("magnetic_field_frame must be a Frame")
    spec = MagneticFieldSpec.from_vector(magnetic_field_T, field_frame=field_frame)
    wl_out, wl_vac, nu_grid = validate_wavelength_grid(
        wavelength_grid_nm, frame=wavelength_frame
    )
    boundary = _prepare_boundary(boundary_stokes, nu_grid.size)

    # Full magnetic/collision stage magnetic + collision SEE calculation (single B/Hamiltonian).
    if precomputed_magnetic_result is None:
        combined = calculate_magnetic_interaction(
            radiation_field,
            atomic_system=system,
            magnetic_field_T=spec.vector_T,
            magnetic_field_frame=field_frame,
            collisions=collisions,
            settings=see_settings,
            line_of_sight_world=line_of_sight_world,
            north_hint_world=north_hint_world,
            compute_zeeman=compute_zeeman_diagnostics,
            doppler_width_km_s=line_profile.doppler_velocity_m_s / 1000.0,
        )
    else:
        combined = precomputed_magnetic_result
        required_attrs = (
            "see_result",
            "magnetic_field",
            "hanle_diagnostics",
            "diagnostics",
            "collision_summary",
            "missing_parameters",
            "warnings",
            "physical_checks_ok",
            "zeeman_result",
            "atomic_model_id",
        )
        if not all(hasattr(combined, attr) for attr in required_attrs):
            raise ValidationError(
                "precomputed_magnetic_result is not a compatible "
                "MagneticCalculationResult-like object"
            )
        recorded_mag = float(combined.magnetic_field["magnitude_T"])
        if not math.isclose(
            recorded_mag,
            spec.magnitude_T,
            rel_tol=1e-11,
            abs_tol=1e-18,
        ):
            raise ValidationError(
                "precomputed_magnetic_result field magnitude does not match "
                "magnetic_field_T supplied to synthesis"
            )
        recorded_world = np.asarray(
            combined.magnetic_field["vector_world_T"], dtype=float
        )
        expected_world = np.asarray(spec.world_vector_T, dtype=float)
        world_scale = max(1.0, float(np.linalg.norm(expected_world)))
        if not np.allclose(
            recorded_world, expected_world, rtol=1e-11, atol=1e-15 * world_scale
        ):
            raise ValidationError(
                "precomputed_magnetic_result field world vector does not match "
                "the magnetic field supplied to synthesis"
            )
        if combined.atomic_model_id != system.model_id:
            raise ValidationError(
                "precomputed_magnetic_result atomic model id does not match "
                "the synthesis atomic_system"
            )
    quant_frame = spec.magnetic_frame if spec.has_field else radiation_field.frame
    if quant_frame is None:
        raise ValidationError("internal error: quantization frame missing")
    coefficients = compute_polarized_line_coefficients(
        frequency_grid_hz=nu_grid,
        number_density_m3=slab.number_density_m3,
        line_profile=line_profile,
        atomic_system=system,
        density_result=combined.see_result,
        magnetic_field_T=spec.magnitude_T,
        quantization_frame=quant_frame,
        line_of_sight_world=line_of_sight_world,
        north_hint_world=north_hint_world,
    )
    if slab.length_m is not None:
        length_m = float(slab.length_m)
        geometry_note = "explicit physical slab length_m"
    else:
        max_eta_i = float(np.max(coefficients.eta_net[0]))
        if not math.isfinite(max_eta_i) or max_eta_i <= 0.0:
            raise ValidationError(
                "optical_depth_tau mode requires positive max eta_net_I"
            )
        length_m = float(slab.optical_depth_tau / max_eta_i)
        geometry_note = (
            "derived length_m = optical_depth_tau / max_nu(eta_net_I) "
            "(relative optical-depth scaling matching HAZEL tau convention)"
        )
    K = (
        coefficients.propagation_matrix
        if coefficients.propagation_matrix is not None
        else build_propagation_matrix(
            coefficients.eta_net[0],
            coefficients.eta_net[1],
            coefficients.eta_net[2],
            coefficients.eta_net[3],
            coefficients.rho_net[0],
            coefficients.rho_net[1],
            coefficients.rho_net[2],
        )
    )
    transfer = solve_homogeneous_slab(
        K,
        coefficients.emission.T,  # (N,4)
        length_m=length_m,
        boundary=boundary,
    )
    raw_stokes = np.asarray(transfer["stokes"], dtype=float)  # (N,4)
    if not np.all(np.isfinite(raw_stokes)):
        raise ValidationError("synthesis produced non-finite Stokes values")
    warnings = list(combined.warnings) + list(coefficients.warnings)
    if synthetic_fixture_note:
        warnings.append(f"Synthetic fixture note: {synthetic_fixture_note}")
    norm_factor = None
    if output_normalization == "relative_to_boundary_I":
        bI = boundary[:, 0]
        if not np.allclose(bI, bI[0], rtol=1e-12, atol=0.0) or bI[0] <= 0.0:
            raise ValidationError(
                "relative_to_boundary_I normalization requires a constant positive boundary I"
            )
        norm_factor = float(bI[0])
        stokes_out = raw_stokes / norm_factor
        stokes_units = STOKES_UNIT_NORMALIZED
        normalization_desc = (
            f"Stokes divided by constant incident boundary I={norm_factor:.12g} "
            "(physical units W m^-2 Hz^-1 sr^-1); raw physical arrays retained in diagnostics"
        )
        normalization_meta = "relative_to_boundary_I"
    else:
        stokes_out = raw_stokes
        stokes_units = STOKES_UNIT_PHYSICAL
        normalization_desc = "physical specific intensity in W m^-2 Hz^-1 sr^-1; line-only homogeneous slab"
        normalization_meta = "physical"
    if np.any(
        stokes_out[:, 0] < -1e-10 * max(1.0, float(np.max(np.abs(stokes_out[:, 0]))))
    ):
        raise ValidationError("synthesis produced negative Stokes I")
    values = {
        name: [float(v) for v in stokes_out[:, i]]
        for i, name in enumerate(STOKES_COLUMNS)
    }
    summary = _stokes_summary([float(v) for v in wl_out], values)
    model_path = system.model_source_path
    model_hash = None
    if model_path:
        try:
            model_hash = hashlib.sha256(Path(model_path).read_bytes()).hexdigest()
        except OSError:
            model_hash = None
    input_configuration = {
        "radiation_field": {
            "label": radiation_field.label,
            "description": radiation_field.describe(),
            "provenance": dict(radiation_field.provenance),
        },
        "magnetic_field": combined.magnetic_field,
        "collision_configuration": combined.collision_summary,
        "wavelength_grid": {
            "values_nm": [float(v) for v in wl_out],
            "frame": wavelength_frame,
            "n_points": int(wl_out.size),
            "min_nm": float(wl_out[0]),
            "max_nm": float(wl_out[-1]),
            "step_nm": float(np.median(np.diff(wl_out))),
        },
        "line_profile": line_profile.to_dict(),
        "slab": slab.to_dict(),
        "derived_slab_length_m": float(length_m),
        "slab_geometry_note": geometry_note,
        "boundary_stokes_input": boundary.tolist(),
        "boundary_units": STOKES_UNIT_PHYSICAL,
        "line_of_sight_world": [
            float(v) for v in np.asarray(list(line_of_sight_world), dtype=float)
        ],
        "north_hint_world": [
            float(v) for v in np.asarray(list(north_hint_world), dtype=float)
        ],
        "output_normalization": output_normalization,
        "see_settings": {
            "radiation_coupling_mode": combined.see_result.solver_diagnostics.get(
                "settings", {}
            ).get("radiation_coupling_mode"),
            "reference_frequency_hz": combined.see_result.solver_diagnostics.get(
                "settings", {}
            ).get("reference_frequency_hz"),
            "include_stimulated_emission": combined.see_result.solver_diagnostics.get(
                "settings", {}
            ).get("include_stimulated_emission"),
            "collision_model": combined.see_result.solver_diagnostics.get(
                "settings", {}
            ).get("collision_model"),
            "condition_number_limit": combined.see_result.solver_diagnostics.get(
                "settings", {}
            ).get("condition_number_limit"),
            "residual_tolerance": combined.see_result.solver_diagnostics.get(
                "settings", {}
            ).get("residual_tolerance"),
            "trace_tolerance": combined.see_result.solver_diagnostics.get(
                "settings", {}
            ).get("trace_tolerance"),
            "positivity_tolerance": combined.see_result.solver_diagnostics.get(
                "settings", {}
            ).get("positivity_tolerance"),
        },
        "synthetic_fixture_note": synthetic_fixture_note,
    }
    provenance = {
        "calculation_date": SYNTHESIS_CALCULATION_DATE,
        "backend_identifier": OUR_SYNTHESIS_BACKEND_ID,
        "implementation": "our implementation (atomic_physics_engine)",
        "software_version": OUR_SYNTHESIS_VERSION,
        "polarized_line_schema_version": POLARIZED_LINE_SCHEMA_VERSION,
        "atomic_model_file": model_path,
        "atomic_model_sha256": model_hash,
        "atomic_model_relation": "NIST two-term M2-A model, unmodified",
        "radiation_field_input": "explicit user-supplied unpolarized RadiationField; no solar/Allen default",
        "hazel_used_for_this_result": False,
        "precomputed_magnetic_result_reused": precomputed_magnetic_result is not None,
        "provenance_extra": dict(provenance_extra or {}),
        "source_modifications": "none (ExoData/frozen snapshot/HAZEL source/Windows .venv untouched)",
        "deterministic_reproduction": "fixed inputs, frequency grid and static date; no timestamps in saved output",
    }
    transfer_summary = {k: v for k, v in transfer.items() if k != "stokes"}
    if "length_m" in transfer_summary and isinstance(
        transfer_summary["length_m"], list
    ):
        lm = transfer_summary["length_m"]
        transfer_summary["length_m_values_count"] = len(lm)
        transfer_summary["length_m_first"] = lm[0] if lm else None
        transfer_summary["length_m_last"] = lm[-1] if lm else None
        transfer_summary.pop("length_m", None)
    diagnostics = {
        "combined_magnetic_solver": {
            "magnetic_field": combined.magnetic_field,
            "solver_diagnostics": combined.see_result.solver_diagnostics,
            "hanle_response_summary": {
                "lower_alignment_K2_norm": combined.hanle_diagnostics["response"][
                    "lower_alignment_K2_norm"
                ],
                "lower_alignment_K2_depolarization_ratio": combined.hanle_diagnostics[
                    "response"
                ]["lower_alignment_K2_depolarization_ratio"],
                "lower_alignment_plane_rotation_Q2": combined.hanle_diagnostics[
                    "response"
                ]["lower_alignment_plane_rotation_Q2"],
                "regimes": combined.hanle_diagnostics["response"].get("regimes"),
            },
            "double_counting_guard": combined.diagnostics["double_counting_guard"],
            "zeeman_result_included": combined.zeeman_result is not None,
        },
        "line_coefficients": {
            "units": {
                "emission": "W m^-3 Hz^-1 sr^-1",
                "eta_abs": "m^-1",
                "eta_stim": "m^-1",
                "eta_net": "m^-1",
                "rho_abs": "m^-1",
                "rho_stim": "m^-1",
                "rho_net": "m^-1",
            },
            "diagnostics": coefficients.diagnostics,
            "line_profile": coefficients.line_profile,
            "observer_frame": coefficients.observer_frame,
            "quantization_frame": coefficients.quantization_frame,
            "summary": {
                "max_abs_emission": [
                    float(v) for v in np.max(np.abs(coefficients.emission), axis=1)
                ],
                "max_abs_eta_abs": [
                    float(v) for v in np.max(np.abs(coefficients.eta_abs), axis=1)
                ],
                "max_abs_eta_net": [
                    float(v) for v in np.max(np.abs(coefficients.eta_net), axis=1)
                ],
                "max_abs_rho_net": [
                    float(v) for v in np.max(np.abs(coefficients.rho_net), axis=1)
                ],
                "integral_emission_I_W_m-2_sr-1": float(
                    np.trapezoid(coefficients.emission[0], coefficients.frequency_hz)
                )
                if nu_grid.size > 1
                else None,
                "max_abs_emission_over_eta_net_I": float(
                    np.max(np.abs(coefficients.emission[0]))
                    / max(float(np.max(np.abs(coefficients.eta_net[0]))), 1e-300)
                ),
            },
            "warnings": list(coefficients.warnings),
        },
        "transfer": transfer_summary,
        "transfer_units": {
            "propagation_matrix": "m^-1",
            "emission_per_length": "W m^-3 Hz^-1 sr^-1",
            "emergent_stokes": stokes_units,
        },
        "normalization_factor": norm_factor,
        "convergence": {
            "see_linear_solve": bool(
                combined.see_result.solver_diagnostics.get("convergence", {}).get(
                    "linear_solve", True
                )
            ),
            "see_physical_checks_ok": bool(combined.physical_checks_ok),
            "matrix_exponential_converged": bool(
                transfer["matrix_exponential_converged"]
            ),
            "stokes_finite": True,
            "stokes_dimensions_valid": [int(stokes_out.shape[0]), 4],
        },
        "stokes_convention": stokes_convention_manifest(),
        "missing_parameters": combined.missing_parameters,
        "limitations": [
            "Homogeneous single slab only; no 3D atmospheric structure, escape, stellar-disk spatial integration, occultation, planet transit geometry or covering fractions.",
            "No continuum opacity/emission, other species, line overlap or scattering phase matrix; line-only coefficients plus external boundary condition.",
            "No magnetic inversion or observational fitting; synthetic configurations are not observations.",
            "Collision-enabled results are conditional on explicitly supplied partial/flagged rate models.",
        ],
    }
    if output_normalization == "relative_to_boundary_I":
        diagnostics["physical_stokes_W_m-2_Hz-1_sr-1"] = {
            name: [float(v) for v in raw_stokes[:, i]]
            for i, name in enumerate(STOKES_COLUMNS)
        }
    assumptions = {
        "scientific_scope": (
            "Atomic polarized spectral synthesis under specified local physical "
            "conditions (He I 10830 M2-A, single homogeneous slab). This is NOT a "
            "complete exoplanet transit, escaping atmosphere, 3D atmosphere, stellar "
            "disk synthesis, planetary LOS integration or magnetic-field inversion."
        ),
        "stokes_reference_convention": (
            "EQ-063a in the observer frame built from line_of_sight_world and "
            "north_hint_world: z=propagation toward observer, x=projected north, "
            "y=k x x, x cross y = k; no RCP/LCP label ambiguity; V>0 pure state E_y=-i E_x."
        ),
        "units": (
            f"physical SI line coefficients; output Stokes units: {stokes_units}; "
            "wavelength_nm frame: " + wavelength_frame
        ),
        "line_profile": str(line_profile.to_dict()),
        "slab": str(slab.to_dict()),
        "radiation_field": (
            "Explicitly supplied unpolarized RadiationField; no solar/Allen default"
        ),
        "magnetic_field": (
            "One uniform field vector passed once into the full SEE and field-dressed "
            "line coefficients; no double counting; no magnetic inversion"
        ),
        "collisions": (
            "Zero collisions unless an explicit CollisionModel was supplied with "
            "collision_model='explicit_rates'; missing rates remain flagged"
        ),
        "provenance": (
            "Atomic model NIST M2-A; this result identifies backend='"
            + OUR_SYNTHESIS_BACKEND_ID
            + "' (our implementation, not HAZEL)"
        ),
        "not_claimed": (
            "No complete planetary transit spectrum, atmospheric escape, 3D structure, "
            "stellar-disk integration, planetary LOS integration or transit covering fraction."
        ),
    }
    result = SynthesisResult(
        schema_version=OUTPUT_SCHEMA_VERSION,
        backend={
            "identifier": OUR_SYNTHESIS_BACKEND_ID,
            "implementation": "native_implementation",
            "framework": "atomic_physics_engine",
            "software_version": OUR_SYNTHESIS_VERSION,
            "hazel_used": False,
            "description": (
                "Independent pure Python/NumPy/SciPy polarized synthesis: density-matrix/magnetic solver "
                "full Hermitian M2-A SEE + field-dressed polarized line coefficients + "
                "EQ-065 homogeneous slab matrix-exponential transfer"
            ),
        },
        atomic_model={
            "identifier": system.model_id,
            "mode": system.mode,
            "system_id": system.system_id,
            "model_file": model_path,
            "model_sha256": model_hash,
            "summary": system.summary(),
        },
        wavelength={
            "unit": "nm",
            "frame": wavelength_frame,
            "values": [float(v) for v in wl_out],
            "vacuum_values_nm": [float(v) for v in wl_vac],
            "grid": {
                "start_nm": float(wl_out[0]),
                "stop_nm": float(wl_out[-1]),
                "n_points": int(wl_out.size),
                "frame": wavelength_frame,
            },
        },
        stokes={
            "columns": list(STOKES_COLUMNS),
            "units": stokes_units,
            "normalization": normalization_desc,
            "normalization_mode": normalization_meta,
            "reference_convention": assumptions["stokes_reference_convention"],
            "eq_063a_sign_basis_mapped": True,
            "values": values,
            "summary": summary,
        },
        input_configuration=input_configuration,
        provenance=provenance,
        warnings=warnings,
        execution={
            "status": "success",
            "calculation_date": SYNTHESIS_CALCULATION_DATE,
            "method": (
                "density-matrix/magnetic solver full Hermitian SEE + field-dressed polarized line "
                "coefficients + exact augmented 5x5 matrix exponential slab transfer"
            ),
            "converged": True,
            "deterministic": True,
        },
        diagnostics=diagnostics,
        assumptions=assumptions,
    )
    result.validation = validate_standard_output(result)
    if not result.validation["ok"]:
        raise ValidationError(
            "our synthesis output failed standardized validation: "
            + "; ".join(result.validation["issues"])
        )
    return result


def line_coefficient_summary(coefficients: PolarizedLineCoefficients) -> dict[str, Any]:
    """Small JSON-friendly summary of a coefficient result."""
    return coefficients.to_summary()
