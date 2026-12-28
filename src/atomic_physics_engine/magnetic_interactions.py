"""Combined Hanle+Zeeman magnetic-interaction interface (magnetic/collision stage).

This module provides the single public calculation that applies a magnetic
field vector to the radiation/SEE stage density-matrix SEE and the exact field-dressed
Zeeman transition calculation simultaneously, without double counting.

Physics separation and coupling
-------------------------------
* One exact within-term magnetic Hamiltonian H_B (EQ-017/EQ-020) is built once
  from the field magnitude.  It enters the SEE Liouville commutator for the
  Hanle effect (populations, coherences, precession, depolarization/rotation)
  and is diagonalized (per M) for the field-dressed energies/eigenvectors that
  determine the Zeeman component frequencies and dipole projections.
* The weak-field linear Zeeman formula is computed only as a labelled
  comparison diagnostic; it is never added to or substituted into the exact
  Hamiltonian.
* Hanle and Zeeman diagnostics remain explicitly distinguishable: Hanle
  diagnostics report relaxation/critical fields/coherence response; Zeeman
  diagnostics report field-dressed levels, component shifts, pi/sigma
  strengths and weak-field validity.  Both refer to the same B vector.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Iterable

import numpy as np

from .atomic_system import HeIAtomicSystem
from .collisions import CollisionModel
from .constants import BOHR_MAGNETON, PLANCK_CONSTANT
from .coordinates import (
    Frame,
    normalize_vector,
    observer_frame,
    rotation_matrix_zyz,
    unit_vector_from_angles,
)
from .errors import ValidationError
from .hanle import (
    effective_relaxation_diagnostics,
    hanle_alignment_response,
    level_lifetimes,
    o20_regime_boundaries,
)
from .radiation_field import RadiationField
from .statistical_equilibrium import (
    SEESolverSettings,
    StatisticalEquilibriumResult,
    solve_statistical_equilibrium,
    weighted_transition_frequency,
)
from .units import tesla_to_gauss
from .zeeman import ZeemanResult, compute_zeeman_result


MAGNETIC_SCHEMA_VERSION = "1.0"
MAGNETIC_CALCULATION_DATE = "2026-12-24"


@dataclass(frozen=True)
class MagneticFieldSpec:
    """Explicit uniform magnetic-field vector with frame and angle metadata."""

    vector_T: tuple[float, float, float]
    field_frame: Frame

    def __post_init__(self):
        arr = np.asarray(self.vector_T, dtype=float).reshape(-1)
        if arr.shape != (3,) or not np.all(np.isfinite(arr)):
            raise ValidationError("magnetic field vector must be finite 3-vector")
        object.__setattr__(self, "vector_T", tuple(float(v) for v in arr))
        if not isinstance(self.field_frame, Frame):
            raise ValidationError("field_frame must be a Frame")

    @classmethod
    def from_magnitude_angles(
        cls,
        field_T: float,
        inclination_rad: float,
        azimuth_rad: float,
        *,
        field_frame: Frame | None = None,
    ) -> "MagneticFieldSpec":
        B = float(field_T)
        theta = float(inclination_rad)
        phi = float(azimuth_rad)
        if not all(math.isfinite(v) for v in (B, theta, phi)):
            raise ValidationError("field magnitude and angles must be finite")
        if B < 0.0:
            raise ValidationError("field magnitude must be >= 0")
        vec = B * unit_vector_from_angles(theta, phi)
        return cls(
            vector_T=tuple(float(v) for v in vec),
            field_frame=field_frame or Frame.world("radiation"),
        )

    @classmethod
    def from_vector(
        cls,
        vector_T: Iterable[float],
        *,
        field_frame: Frame | None = None,
    ) -> "MagneticFieldSpec":
        arr = np.asarray(list(vector_T), dtype=float).reshape(-1)
        if arr.shape != (3,):
            raise ValidationError("magnetic_field_T must be a 3-vector")
        return cls(
            vector_T=tuple(float(v) for v in arr),
            field_frame=field_frame or Frame.world("radiation"),
        )

    @property
    def vector(self) -> np.ndarray:
        return np.asarray(self.vector_T, dtype=float)

    @property
    def magnitude_T(self) -> float:
        return float(np.linalg.norm(self.vector))

    @property
    def magnitude_G(self) -> float:
        return float(tesla_to_gauss(self.magnitude_T))

    @property
    def has_field(self) -> bool:
        return self.magnitude_T > 0.0

    @property
    def unit_vector_local(self) -> tuple[float, float, float] | None:
        if not self.has_field:
            return None
        u = self.vector / self.magnitude_T
        return tuple(float(v) for v in u)

    @property
    def inclination_rad(self) -> float | None:
        if not self.has_field:
            return None
        return float(math.acos(max(-1.0, min(1.0, self.vector[2] / self.magnitude_T))))

    @property
    def azimuth_rad(self) -> float | None:
        if not self.has_field:
            return None
        return float(math.atan2(self.vector[1], self.vector[0]))

    @property
    def inclination_deg(self) -> float | None:
        inc = self.inclination_rad
        return None if inc is None else float(math.degrees(inc))

    @property
    def azimuth_deg(self) -> float | None:
        az = self.azimuth_rad
        return None if az is None else float(math.degrees(az))

    @property
    def world_vector_T(self) -> np.ndarray:
        return self.field_frame.axes @ self.vector

    @property
    def magnetic_frame(self) -> Frame | None:
        """Frame with z along B, matching the radiation/SEE solver construction."""
        if not self.has_field:
            return None
        B_world = self.world_vector_T
        x_hint_world = self.field_frame.axes @ np.array([1.0, 0.0, 0.0])
        return Frame.from_z_axis("magnetic", z_axis=B_world, x_hint=x_hint_world)

    def to_dict(self) -> dict[str, Any]:
        mag_frame = self.magnetic_frame
        return {
            "vector_input_frame_T": [float(v) for v in self.vector_T],
            "input_frame_name": self.field_frame.name,
            "input_frame_axes_columns_world": self.field_frame.axes.tolist(),
            "vector_world_T": self.world_vector_T.tolist(),
            "magnitude_T": self.magnitude_T,
            "magnitude_G": self.magnitude_G,
            "inclination_rad": self.inclination_rad,
            "inclination_deg": self.inclination_deg,
            "azimuth_rad": self.azimuth_rad,
            "azimuth_deg": self.azimuth_deg,
            "unit_vector_input_frame": self.unit_vector_local,
            "inclination_azimuth_reference": (
                "Spherical polar angle theta from +z of input frame and azimuth "
                "phi=atan2(By,Bx) in that frame"
            ),
            "zero_field_angle_convention": (
                "For B=0 inclination/azimuth are undefined (recorded as null)"
            ),
            "magnetic_quantization_frame_name": None
            if mag_frame is None
            else mag_frame.name,
            "magnetic_quantization_frame_axes_columns_world": (
                None if mag_frame is None else mag_frame.axes.tolist()
            ),
        }


@dataclass
class MagneticCalculationResult:
    schema_version: str
    calculation_date: str
    atomic_model_id: str
    system_id: str
    magnetic_field: dict[str, Any]
    see_result: StatisticalEquilibriumResult
    zeeman_result: ZeemanResult | None
    hanle_diagnostics: dict[str, Any]
    collision_summary: dict[str, Any]
    diagnostics: dict[str, Any]
    assumptions: list[str]
    missing_parameters: dict[str, Any]
    warnings: list[str]
    physical_checks_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "calculation_date": self.calculation_date,
            "atomic_model": {
                "identifier": self.atomic_model_id,
                "mode": self.see_result.atomic_model_mode,
                "system_id": self.system_id,
            },
            "magnetic_field": self.magnetic_field,
            "see_result": self.see_result.to_dict(),
            "zeeman_result": None
            if self.zeeman_result is None
            else self.zeeman_result.to_dict(),
            "hanle_diagnostics": self.hanle_diagnostics,
            "collision_summary": self.collision_summary,
            "diagnostics": self.diagnostics,
            "assumptions": list(self.assumptions),
            "missing_parameters": self.missing_parameters,
            "warnings": list(self.warnings),
            "physical_checks_ok": bool(self.physical_checks_ok),
        }

    def compact_summary(self) -> dict[str, Any]:
        """Smaller JSON summary for reproducible examples/reports."""
        diag = self.diagnostics
        zr = self.zeeman_result
        return {
            "schema_version": self.schema_version,
            "calculation_date": self.calculation_date,
            "atomic_model": {
                "identifier": self.atomic_model_id,
                "system_id": self.system_id,
            },
            "magnetic_field": self.magnetic_field,
            "see_summary": {
                "trace_lower": self.see_result.trace_lower,
                "trace_upper": self.see_result.trace_upper,
                "lower_normalized_populations": self.see_result.lower_normalized_populations(),
                "alignment": self.see_result.alignment,
                "solver_diagnostics": {
                    k: self.see_result.solver_diagnostics.get(k)
                    for k in (
                        "method",
                        "linear_system_dimension",
                        "condition_number",
                        "residual_scaled_inf",
                        "relative_linear_residual",
                        "trace_error",
                        "min_eigenvalue_global",
                        "positivity_ok",
                        "physical_checks_ok",
                        "rank_estimate",
                        "nullity_estimate",
                    )
                },
                "collision_summary_compact": {
                    "collision_model": self.collision_summary.get("collision_model"),
                    "model_id": self.collision_summary.get("model_id"),
                    "active_process_count": self.collision_summary.get(
                        "active_process_count"
                    ),
                    "missing_required_processes": self.collision_summary.get(
                        "missing_required_processes"
                    ),
                    "quality_flags": self.collision_summary.get("quality_flags"),
                },
            },
            "hanle_diagnostics": self.hanle_diagnostics,
            "zeeman_summary": None
            if zr is None
            else {
                "field_T": zr.field_T,
                "field_G": zr.field_G,
                "component_count": len(zr.components),
                "components": zr.components,
                "diagnostics": {
                    k: v
                    for k, v in zr.diagnostics.items()
                    if k not in {"field_dressed_terms"}
                },
                "warnings": zr.warnings,
            },
            "diagnostics": {
                k: v
                for k, v in diag.items()
                if k
                not in {
                    "field_dressed_terms_summary",
                }
            },
            "warnings": list(self.warnings),
            "physical_checks_ok": bool(self.physical_checks_ok),
        }


def calculate_magnetic_interaction(
    radiation: RadiationField,
    *,
    atomic_system: HeIAtomicSystem | None = None,
    magnetic_field_T: Iterable[float] = (0.0, 0.0, 0.0),
    magnetic_field_frame: Frame | None = None,
    collisions: CollisionModel | None = None,
    settings: SEESolverSettings | None = None,
    line_of_sight_world: Iterable[float] | None = None,
    north_hint_world: Iterable[float] = (0.0, 0.0, 1.0),
    compute_zeeman: bool = True,
    include_metastable_m1_lifetime: bool = True,
    catalog: Any | None = None,
    weak_field_mixing_tolerance: float = 1e-4,
    weak_field_shift_tolerance_fraction: float = 1e-2,
    doppler_width_km_s: float | None = None,
) -> MagneticCalculationResult:
    """Run the combined full-SEE Hanle + exact field-dressed Zeeman calculation.

    The field vector is specified in ``magnetic_field_frame`` (default
    ``radiation.frame``) exactly as in the radiation/SEE solver.  The same B vector
    is passed once into the SEE Hamiltonian and the same field magnitude is
    used for the field-dressed Zeeman eigenvalues/eigenvectors; no independent
    post-hoc magnetic correction is added.
    """
    if not isinstance(radiation, RadiationField):
        raise ValidationError("radiation must be a RadiationField")
    system = atomic_system or HeIAtomicSystem.load_default()
    field_frame = magnetic_field_frame or radiation.frame
    if not isinstance(field_frame, Frame):
        raise ValidationError("magnetic_field_frame must be a Frame")
    spec = MagneticFieldSpec.from_vector(magnetic_field_T, field_frame=field_frame)
    if settings is None:
        settings = SEESolverSettings(
            collision_model="explicit_rates" if collisions is not None else "none"
        )
    # Solve full SEE (normative Hanle-containing physics) exactly once.
    see_result = solve_statistical_equilibrium(
        radiation,
        atomic_system=system,
        magnetic_field_T=spec.vector_T,
        magnetic_field_frame=field_frame,
        settings=settings,
        collision_model=collisions,
    )
    # Zero-field reference in the SAME quantization frame for rotation/depol.
    if spec.has_field:
        quant_frame = spec.magnetic_frame
        if quant_frame is None:  # pragma: no cover
            raise ValidationError("nonzero field must define a magnetic frame")
        ref_result = solve_statistical_equilibrium(
            radiation,
            atomic_system=system,
            magnetic_field_T=(0.0, 0.0, 0.0),
            magnetic_field_frame=field_frame,
            quantization_frame=quant_frame,
            settings=settings,
            collision_model=collisions,
        )
    else:
        quant_frame = radiation.frame
        ref_result = see_result
    relax_diag = effective_relaxation_diagnostics(
        radiation,
        system,
        collisions=collisions,
        settings=settings,
        include_metastable_m1=include_metastable_m1_lifetime,
        catalog=catalog,
    )
    hanle_response = hanle_alignment_response(
        see_result,
        ref_result,
        field_T=spec.magnitude_T,
        atomic_system=system,
        relaxation_diagnostics=relax_diag,
    )
    boundaries = o20_regime_boundaries(
        radiation,
        system,
        nbar=relax_diag["radiative_pumping_lower"]["terms"][0]["nbar"]
        if relax_diag["radiative_pumping_lower"]["terms"]
        else None,
        doppler_width_km_s=doppler_width_km_s,
    )

    obs_frame = None
    if line_of_sight_world is not None:
        obs_frame = observer_frame(
            line_of_sight_world, reference_north_world=north_hint_world
        )
    zeeman_result = None
    if compute_zeeman:
        zeeman_result = compute_zeeman_result(
            system,
            spec.magnitude_T,
            magnetic_frame=quant_frame,
            observer_frame_object=obs_frame,
            weak_field_mixing_tolerance=weak_field_mixing_tolerance,
            weak_field_shift_tolerance_fraction=weak_field_shift_tolerance_fraction,
        )

    # Diagnostics manifest: every magnetic calculation records field, levels,
    # Lande factors, lifetimes, critical fields, collision inputs, missing
    # parameters, numerical method and solver convergence.
    level_table = []
    for term_key in ("lower", "upper"):
        for J in sorted({st.J for st in system.states_for(term_key)}):
            levels = [st for st in system.states_for(term_key, J)]
            level_info = levels[0]
            level_table.append(
                {
                    "term": system.terms[term_key]["label"],
                    "term_key": term_key,
                    "J": float(J),
                    "L": float(level_info.L),
                    "S": float(level_info.S),
                    "g_J_LS": float(system.lande_g(term_key, J)),
                    "energy_cm-1": float(level_info.energy_cm),
                    "degeneracy_2J+1": int(len(levels)),
                    "lifetime_s": (
                        float(1.0 / system.transitions[J].A_ul_s)
                        if term_key == "upper"
                        else relax_diag["lifetimes"]["lower"].get(
                            "metastable_lifetime_s"
                        )
                    ),
                    "lifetime_note": (
                        "radiative 1/A_ul"
                        if term_key == "upper"
                        else "metastable M1 1/A31; not Hanle coherence lifetime"
                    ),
                }
            )
    collision_summary = see_result.collision_summary
    missing_names = list(system.missing_parameter_names)
    collision_missing = collision_summary.get("missing_required_processes", [])
    double_counting_guard = {
        "single_magnetic_hamiltonian_used": True,
        "single_field_vector_used": True,
        "hanle_contribution": (
            "H_B enters the density-matrix SEE commutator -i/hbar[H_atom+H_B,rho] once; "
            "magnetic sublevel mixing and coherence precession act on the full "
            "density matrix and its response is reported in hanle_diagnostics."
        ),
        "zeeman_contribution": (
            "Transition frequencies and dipole strengths use eigenvalues and "
            "eigenvectors of the same H_atom+H_B and the same CG dipole blocks; "
            "no additional Zeeman term is added to the SEE."
        ),
        "weak_field_formula_role": (
            "Weak-field linear Zeeman frequencies are retained only as labelled "
            "diagnostic comparisons and never added to or substituted into the "
            "exact combined result."
        ),
        "no_isolated_hanle_factor_substitution": (
            "The single-coherence EQ-043/EQ-044 formula is a diagnostic only; "
            "the normative Hanle response is the full SEE result."
        ),
    }
    warnings: list[str] = []
    warnings.extend(see_result.warnings)
    warnings.extend(hanle_response.get("warnings", []))
    if zeeman_result is not None:
        warnings.extend(zeeman_result.warnings)
    if not spec.has_field:
        warnings.append(
            "B=0 exactly: both Hanle precession/depolarization and Zeeman "
            "splitting vanish; field inclination/azimuth are undefined."
        )
    if collisions is None:
        warnings.append(
            "Collision model is 'none'; collisional depolarization/alignment "
            "destruction and transfer are omitted and missing rates are recorded."
        )
    elif collision_missing:
        warnings.append(
            "Collision model is partial; omitted/missing processes: "
            + ", ".join(collision_missing)
        )
    physical_ok = bool(see_result.physical_checks_ok)
    if zeeman_result is not None:
        physical_ok = physical_ok and (
            zeeman_result.diagnostics["strength_sum_rule"]["max_abs_sum_minus_one"]
            <= 1e-8
        )

    assumptions = list(see_result.assumptions)
    assumptions.extend(relax_diag.get("assumptions", []))
    assumptions.extend(
        [
            "Combined calculation uses one magnetic Hamiltonian and one field vector; Hanle (density-matrix coherence response) and Zeeman (field-dressed transition shifts/strengths) are not added as independent scalar effects.",
            "Exact H_B is within each LS term only, no inter-term mixing/hyperfine/3He; weak-field linear Zeeman formulas are diagnostic and flagged outside validity.",
            "Zeeman polarization geometry uses the adjacent selected transition dipole block and EQ-063a; it is not an emergent planetary or slab Stokes spectrum and no HAZEL V-sign convention is assumed.",
        ]
    )
    if zeeman_result is not None:
        assumptions.extend(zeeman_result.diagnostics.get("assumptions", []))

    diagnostics = {
        "magnetic_field": spec.to_dict(),
        "atomic_levels": level_table,
        "lande_factors": {
            "lower_J1": float(system.lande_g("lower", 1.0)),
            "upper_J0": float(system.lande_g("upper", 0.0)),
            "upper_J1": float(system.lande_g("upper", 1.0)),
            "upper_J2": float(system.lande_g("upper", 2.0)),
            "origin": (
                "DERIVED LS-coupling estimates (g_L=1,g_S=2); not measured"
                if system.g_L == 1.0 and system.g_S == 2.0
                else f"custom LS Hamiltonian g_L={system.g_L:g}, g_S={system.g_S:g} (sensitivity configuration)"
            ),
        },
        "lifetimes": relax_diag["lifetimes"],
        "critical_hanle_fields": relax_diag["critical_hanle_fields"],
        "o20_regime_boundaries": boundaries,
        "collision_inputs": collision_summary,
        "missing_physical_parameters": {
            "atomic_model_missing_parameter_names": missing_names,
            "collision_missing_required_processes": collision_missing,
            "measured_lande_g_status": "MISSING; LS-derived values used",
            "a_ul_f_uncertainty_status": "MISSING quantitative uncertainty; NIST accuracy AAA only",
            "photoionization_recombination_status": "MISSING tables; closed two-term model",
        },
        "numerical_method": {
            "see_solver": see_result.solver_diagnostics.get("method"),
            "see_linear_system_dimension": see_result.solver_diagnostics.get(
                "linear_system_dimension"
            ),
            "zeeman_eigenproblem": "direct dense Hermitian eigh per term/M (numpy.linalg.eigh)",
            "roots_or_iterations": "none (direct dense solves)",
        },
        "solver_convergence": {
            "linear_solve": bool(
                see_result.solver_diagnostics.get("convergence", {}).get(
                    "linear_solve", True
                )
            ),
            "residual_scaled_inf": see_result.solver_diagnostics.get(
                "residual_scaled_inf"
            ),
            "relative_linear_residual": see_result.solver_diagnostics.get(
                "relative_linear_residual"
            ),
            "trace_error": see_result.solver_diagnostics.get("trace_error"),
            "condition_number": see_result.solver_diagnostics.get("condition_number"),
            "rank_estimate": see_result.solver_diagnostics.get("rank_estimate"),
            "nullity_estimate": see_result.solver_diagnostics.get("nullity_estimate"),
            "positivity_ok": see_result.solver_diagnostics.get("positivity_ok"),
            "physical_checks_ok": see_result.diagnostics.get("physical_checks_ok")
            if hasattr(see_result, "diagnostics")
            else see_result.solver_diagnostics.get("physical_checks_ok"),
            "zeeman_strength_sum_rule_max_abs_error": (
                None
                if zeeman_result is None
                else zeeman_result.diagnostics["strength_sum_rule"][
                    "max_abs_sum_minus_one"
                ]
            ),
        },
        "hanle_zeeman_separation": {
            "hanle": "normative full-SEE density-matrix magnetic response",
            "zeeman": "field-dressed transition energies/dipole polarization geometry",
            "double_counting_guard": double_counting_guard,
        },
        "double_counting_guard": double_counting_guard,
        "separate_contributions": {
            "hanle_alignment_depolarization_ratio_lower": hanle_response.get(
                "lower_alignment_K2_depolarization_ratio"
            ),
            "hanle_alignment_plane_rotation_Q2": hanle_response.get(
                "lower_alignment_plane_rotation_Q2"
            ),
            "zeeman_component_count": 0
            if zeeman_result is None
            else len(zeeman_result.components),
            "zeeman_weak_field_valid": None
            if zeeman_result is None
            else zeeman_result.diagnostics["weak_field_validity"]["valid"],
            "zeeman_max_abs_shift_MHz": None
            if zeeman_result is None or not zeeman_result.components
            else max(
                abs(float(c["shift_exact_from_zero_field_transition_MHz"]))
                for c in zeeman_result.components
            ),
        },
    }

    missing = dict(see_result.missing_parameters)
    missing["collision_missing_required_processes"] = collision_missing
    missing["magnetic_parameter_note"] = (
        "Measured Lande g-factors and quantitative A/f uncertainties are MISSING; "
        "collision/photoionization/recombination rates remain MISSING/incomplete; "
        "no arbitrary constants have been inserted."
    )

    return MagneticCalculationResult(
        schema_version=MAGNETIC_SCHEMA_VERSION,
        calculation_date=MAGNETIC_CALCULATION_DATE,
        atomic_model_id=system.model_id,
        system_id=system.system_id,
        magnetic_field=spec.to_dict(),
        see_result=see_result,
        zeeman_result=zeeman_result,
        hanle_diagnostics={
            "field": spec.to_dict(),
            "relaxation_and_critical_fields": relax_diag,
            "response": hanle_response,
            "o20_regime_boundaries": boundaries,
        },
        collision_summary=collision_summary,
        diagnostics=diagnostics,
        assumptions=assumptions,
        missing_parameters=missing,
        warnings=warnings,
        physical_checks_ok=physical_ok,
    )


def calculate_magnetic_interaction_angles(
    radiation: RadiationField,
    *,
    field_T: float,
    inclination_rad: float,
    azimuth_rad: float,
    field_frame: Frame | None = None,
    **kwargs: Any,
) -> MagneticCalculationResult:
    """Convenience wrapper: field magnitude + inclination/azimuth in field_frame."""
    frame = field_frame or radiation.frame
    spec = MagneticFieldSpec.from_magnitude_angles(
        field_T, inclination_rad, azimuth_rad, field_frame=frame
    )
    return calculate_magnetic_interaction(
        radiation,
        magnetic_field_T=spec.vector_T,
        magnetic_field_frame=spec.field_frame,
        **kwargs,
    )
