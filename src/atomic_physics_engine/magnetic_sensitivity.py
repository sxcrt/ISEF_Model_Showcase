"""Systematic magnetic-field sensitivity scans and ambiguity diagnostics.

All scans call the combined full-SEE + field-dressed calculation; no isolated
Hanle formula is used to generate scan results.  Regime labels are based on
EQ-045 critical fields with explicit diagnostic thresholds and never imply
that a saturated linear-polarization signal uniquely determines |B|.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

from .atomic_system import HeIAtomicSystem
from .coordinates import Frame
from .errors import ValidationError
from .magnetic_interactions import (
    MagneticCalculationResult,
    calculate_magnetic_interaction,
)


def _record_from_result(
    result: MagneticCalculationResult,
    *,
    inclination_rad: float | None,
    azimuth_rad: float | None,
    requested_magnitude_T: float,
) -> dict[str, Any]:
    resp = result.hanle_diagnostics["response"]
    regimes = resp.get("regimes", {})
    rot = resp.get("lower_alignment_plane_rotation_Q2", {})
    zr = result.zeeman_result
    weak = None if zr is None else zr.diagnostics["weak_field_validity"]
    max_shift_MHz = None
    if zr is not None and zr.components:
        max_shift_MHz = max(
            abs(float(c["shift_exact_from_zero_field_transition_MHz"]))
            for c in zr.components
        )
    return {
        "requested_field_magnitude_T": float(requested_magnitude_T),
        "field_magnitude_T": float(result.magnetic_field["magnitude_T"]),
        "field_magnitude_G": float(result.magnetic_field["magnitude_G"]),
        "field_vector_input_frame_T": result.magnetic_field["vector_input_frame_T"],
        "inclination_rad": inclination_rad,
        "inclination_deg": None
        if inclination_rad is None
        else float(math.degrees(inclination_rad)),
        "azimuth_rad": azimuth_rad,
        "azimuth_deg": None
        if azimuth_rad is None
        else float(math.degrees(azimuth_rad)),
        "lower_alignment_K2_norm": resp["lower_alignment_K2_norm"],
        "lower_alignment_K2_depolarization_ratio": resp[
            "lower_alignment_K2_depolarization_ratio"
        ],
        "lower_alignment_plane_rotation_Q2_rad": rot.get(
            "half_phase_linear_rotation_rad"
        )
        if rot.get("available")
        else None,
        "lower_alignment_plane_rotation_Q2_deg": rot.get(
            "half_phase_linear_rotation_deg"
        )
        if rot.get("available")
        else None,
        "lower_orientation_K1_norm": resp["lower_orientation_K1_norm"],
        "upper_alignment_K2_K3_K4_norm": resp["upper_alignment_K2_K3_K4_norm"],
        "lower_rho20_real": resp["lower_rho20"]["real"],
        "lower_rho22_real": resp["lower_rho22"]["real"],
        "lower_rho22_imag": resp["lower_rho22"]["imag"],
        "lower_regime": regimes.get("lower_K2_Q2", {}).get("regime"),
        "lower_B_over_BH": regimes.get("lower_K2_Q2", {}).get("ratio_B_over_BH"),
        "upper_J1_regime": regimes.get("upper_K2_Q2", {}).get("J=1", {}).get("regime"),
        "upper_J2_regime": regimes.get("upper_K2_Q2", {}).get("J=2", {}).get("regime"),
        "zeeman_component_count": None if zr is None else len(zr.components),
        "zeeman_weak_field_valid": None if weak is None else weak["valid"],
        "zeeman_max_mixing_fraction_non_dominant": None
        if weak is None
        else weak["max_mixing_fraction_non_dominant"],
        "zeeman_max_abs_shift_MHz": max_shift_MHz,
        "see_condition_number": result.see_result.solver_diagnostics.get(
            "condition_number"
        ),
        "see_min_eigenvalue_global": result.see_result.solver_diagnostics.get(
            "min_eigenvalue_global"
        ),
        "physical_checks_ok": bool(result.physical_checks_ok),
    }


def _ambiguity_summary() -> dict[str, Any]:
    return {
        "field_sign_ambiguity": (
            "Pure K=2 linear alignment is invariant under B -> -B; linear "
            "polarization alone does not determine the sign of the vector field."
        ),
        "van_vleck_orientation_ambiguity": (
            "Linear-polarization direction has a 90-degree Van Vleck-type "
            "ambiguity because alignment sign can differ between fine-structure "
            "components (e.g. He I J=0 versus J=1,2)."
        ),
        "saturated_hanle_magnitude_loss": (
            "For B >> B_H the lower-level Hanle response approaches a plateau; "
            "a saturated linear-polarization signal has weak/vanishing sensitivity "
            "to |B| and does NOT uniquely determine magnetic-field strength. "
            "Field strength requires intermediate-Hanle data, circular Zeeman V, "
            "resolved Zeeman components, independent geometry or relaxation-rate constraints."
        ),
        "relaxation_rate_dependence": (
            "Critical fields and depolarization depend on the effective coherence "
            "relaxation rate Gamma_eff; unknown collisions or radiation pumping "
            "can trade off against B unless constrained independently."
        ),
        "smooth_regime_boundaries": (
            "Weak/intermediate/saturated thresholds are reporting conventions; "
            "depolarization changes smoothly, not as sharp transitions."
        ),
    }


def _base_scan_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [r for r in records if r.get("physical_checks_ok")]
    regimes = sorted({r.get("lower_regime") for r in records if r.get("lower_regime")})
    upper_regimes = sorted(
        {
            x
            for r in records
            for x in (r.get("upper_J1_regime"), r.get("upper_J2_regime"))
            if x
        }
    )
    return {
        "point_count": len(records),
        "physical_checks_passed_points": len(valid),
        "lower_regimes_observed": regimes,
        "upper_regimes_observed": upper_regimes,
        "max_lower_alignment_K2_norm": max(
            (r["lower_alignment_K2_norm"] for r in records), default=None
        ),
        "min_lower_alignment_K2_norm": min(
            (r["lower_alignment_K2_norm"] for r in records), default=None
        ),
        "max_lower_rotation_Q2_deg": max(
            (
                abs(r["lower_alignment_plane_rotation_Q2_deg"])
                for r in records
                if r["lower_alignment_plane_rotation_Q2_deg"] is not None
            ),
            default=None,
        ),
        "ambiguity_and_limitations": _ambiguity_summary(),
    }


def scan_hanle_field_strength(
    radiation,
    field_magnitudes_T: Iterable[float],
    *,
    atomic_system: HeIAtomicSystem | None = None,
    inclination_rad: float = 0.0,
    azimuth_rad: float = 0.0,
    field_frame: Frame | None = None,
    collisions: Any | None = None,
    settings: Any | None = None,
    line_of_sight_world: Iterable[float] | None = None,
    north_hint_world: Iterable[float] = (0.0, 0.0, 1.0),
    include_zeeman: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    """Scan |B| at fixed orientation using the full combined calculation."""
    system = atomic_system or HeIAtomicSystem.load_default()
    frame = field_frame or radiation.frame
    values = [float(v) for v in field_magnitudes_T]
    if not values:
        raise ValidationError("field_magnitudes_T must be non-empty")
    if any((not math.isfinite(v)) or v < 0.0 for v in values):
        raise ValidationError("field magnitudes must be finite and >= 0")
    records: list[dict[str, Any]] = []
    critical_fields = None
    first = True
    for B in values:
        vec = (
            B * math.sin(inclination_rad) * math.cos(azimuth_rad),
            B * math.sin(inclination_rad) * math.sin(azimuth_rad),
            B * math.cos(inclination_rad),
        )
        result = calculate_magnetic_interaction(
            radiation,
            atomic_system=system,
            magnetic_field_T=vec,
            magnetic_field_frame=frame,
            collisions=collisions,
            settings=settings,
            line_of_sight_world=line_of_sight_world,
            north_hint_world=north_hint_world,
            compute_zeeman=include_zeeman,
            **kwargs,
        )
        if first:
            critical_fields = result.diagnostics["critical_hanle_fields"]
            first = False
        records.append(
            _record_from_result(
                result,
                inclination_rad=inclination_rad if B > 0 else None,
                azimuth_rad=azimuth_rad if B > 0 else None,
                requested_magnitude_T=B,
            )
        )
    return {
        "scan_type": "field_strength",
        "fixed_inclination_rad": float(inclination_rad),
        "fixed_azimuth_rad": float(azimuth_rad),
        "field_frame_name": frame.name,
        "records": records,
        "critical_hanle_fields": critical_fields,
        "summary": _base_scan_summary(records),
    }


def scan_hanle_orientations(
    radiation,
    field_T: float,
    *,
    atomic_system: HeIAtomicSystem | None = None,
    inclinations_rad: Iterable[float] = (0.0,),
    azimuths_rad: Iterable[float] = (0.0,),
    field_frame: Frame | None = None,
    collisions: Any | None = None,
    settings: Any | None = None,
    line_of_sight_world: Iterable[float] | None = None,
    north_hint_world: Iterable[float] = (0.0, 0.0, 1.0),
    include_zeeman: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    """Scan magnetic inclination and azimuth at fixed |B|."""
    system = atomic_system or HeIAtomicSystem.load_default()
    frame = field_frame or radiation.frame
    B = float(field_T)
    if not math.isfinite(B) or B < 0.0:
        raise ValidationError("field_T must be finite and >= 0")
    incl = [float(v) for v in inclinations_rad]
    az = [float(v) for v in azimuths_rad]
    if not incl or not az:
        raise ValidationError("inclinations_rad and azimuths_rad must be non-empty")
    records: list[dict[str, Any]] = []
    critical_fields = None
    first = True
    for theta in incl:
        for phi in az:
            vec = (
                B * math.sin(theta) * math.cos(phi),
                B * math.sin(theta) * math.sin(phi),
                B * math.cos(theta),
            )
            result = calculate_magnetic_interaction(
                radiation,
                atomic_system=system,
                magnetic_field_T=vec,
                magnetic_field_frame=frame,
                collisions=collisions,
                settings=settings,
                line_of_sight_world=line_of_sight_world,
                north_hint_world=north_hint_world,
                compute_zeeman=include_zeeman,
                **kwargs,
            )
            if first:
                critical_fields = result.diagnostics["critical_hanle_fields"]
                first = False
            records.append(
                _record_from_result(
                    result,
                    inclination_rad=theta if B > 0 else None,
                    azimuth_rad=phi if B > 0 else None,
                    requested_magnitude_T=B,
                )
            )
    return {
        "scan_type": "orientation",
        "field_magnitude_T": B,
        "field_magnitude_G": B * 1.0e4,
        "field_frame_name": frame.name,
        "inclinations_rad": incl,
        "azimuths_rad": az,
        "records": records,
        "critical_hanle_fields": critical_fields,
        "summary": _base_scan_summary(records),
    }


def scan_magnetic_sensitivity(
    radiation,
    *,
    field_magnitudes_T: Iterable[float] | None = None,
    field_T: float | None = None,
    inclination_rad: float = 0.0,
    azimuth_rad: float = 0.0,
    inclinations_rad: Iterable[float] | None = None,
    azimuths_rad: Iterable[float] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Dispatch to field-strength or orientation scan.

    Supply either ``field_magnitudes_T`` for a magnitude sweep at fixed
    orientation, or ``field_T`` plus optional inclination/azimuth lists for an
    orientation sweep.
    """
    if field_magnitudes_T is not None:
        if (
            field_T is not None
            or inclinations_rad is not None
            or azimuths_rad is not None
        ):
            raise ValidationError(
                "use either field_magnitudes_T (fixed orientation) or field_T "
                "with inclinations_rad/azimuths_rad (orientation scan), not both"
            )
        return scan_hanle_field_strength(
            radiation,
            field_magnitudes_T,
            inclination_rad=inclination_rad,
            azimuth_rad=azimuth_rad,
            **kwargs,
        )
    if field_T is None:
        raise ValidationError("field_T is required for an orientation scan")
    return scan_hanle_orientations(
        radiation,
        field_T,
        inclinations_rad=(0.0,) if inclinations_rad is None else inclinations_rad,
        azimuths_rad=(0.0,) if azimuths_rad is None else azimuths_rad,
        **kwargs,
    )
