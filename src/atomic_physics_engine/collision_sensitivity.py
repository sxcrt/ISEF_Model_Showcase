"""Controlled collision-sensitivity calculations (magnetic/collision stage).

All scans compare full-SEE magnetic calculations at fixed radiation/field and
explicitly label synthetic/sensitivity-assumed rates.  Rates sourced from the
acquired O20 electron spin-exchange estimate remain labelled order-of-
magnitude and rank-independent; no sensitivity-scan value is claimed to be an
experimentally established collision rate.
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Iterable, Mapping

import numpy as np

from .atomic_system import HeIAtomicSystem
from .collisions import (
    CollisionModel,
    build_depolarization_model,
    build_electron_spin_exchange_depolarization_model,
    load_acquired_collision_catalog,
)
from .hanle import radiative_pumping_rate_lower_s_inv
from .magnetic_interactions import calculate_magnetic_interaction
from .statistical_equilibrium import SEESolverSettings


def _case_record(
    case_id: str, result, *, extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    resp = result.hanle_diagnostics["response"]
    relax = result.hanle_diagnostics["relaxation_and_critical_fields"]
    cfs = relax["critical_hanle_fields"]

    def _cf(term_key: str, J: float, K: int, Q_abs: int):
        for item in cfs:
            if (
                item.get("term_key") == term_key
                and abs(float(item.get("J", -1.0)) - J) < 1e-9
                and int(item.get("K", -1)) == K
                and int(item.get("Q_abs", -1)) == Q_abs
            ):
                return item.get("B_H_G")
        return None

    rec = {
        "case_id": case_id,
        "collision_model": result.collision_summary.get("collision_model"),
        "collision_model_id": result.collision_summary.get("model_id"),
        "active_process_count": result.collision_summary.get("active_process_count"),
        "collision_quality_flags": result.collision_summary.get("quality_flags"),
        "missing_required_processes": result.collision_summary.get(
            "missing_required_processes"
        ),
        "collision_trace_conserving_internal_transfer": result.collision_summary.get(
            "trace_conserving_internal_transfer"
        ),
        "trace_lower": result.see_result.trace_lower,
        "trace_upper": result.see_result.trace_upper,
        "lower_normalized_populations": result.see_result.lower_normalized_populations(),
        "lower_alignment_K2_norm": resp["lower_alignment_K2_norm"],
        "lower_alignment_K2_depolarization_ratio": resp[
            "lower_alignment_K2_depolarization_ratio"
        ],
        "lower_orientation_K1_norm": resp["lower_orientation_K1_norm"],
        "upper_alignment_K2_K3_K4_norm": resp["upper_alignment_K2_K3_K4_norm"],
        "lower_rho20_real": resp["lower_rho20"]["real"],
        "lower_rho22_real": resp["lower_rho22"]["real"],
        "lower_rho22_imag": resp["lower_rho22"]["imag"],
        "lower_critical_field_K2Q2_G": _cf("lower", 1.0, 2, 2),
        "upper_J1_critical_field_K2Q2_G": _cf("upper", 1.0, 2, 2),
        "upper_J2_critical_field_K2Q2_G": _cf("upper", 2.0, 2, 2),
        "lower_regime_K2Q2": resp.get("regimes", {})
        .get("lower_K2_Q2", {})
        .get("regime"),
        "upper_J1_regime_K2Q2": resp.get("regimes", {})
        .get("upper_K2_Q2", {})
        .get("J=1", {})
        .get("regime"),
        "solver_condition_number": result.see_result.solver_diagnostics.get(
            "condition_number"
        ),
        "solver_min_eigenvalue_global": result.see_result.solver_diagnostics.get(
            "min_eigenvalue_global"
        ),
        "solver_physical_checks_ok": result.see_result.solver_diagnostics.get(
            "physical_checks_ok"
        ),
        "physical_checks_ok": bool(result.physical_checks_ok),
        "warnings": list(result.warnings),
    }
    if extra:
        rec.update(extra)
    return rec


def compare_collision_cases(
    radiation,
    cases: Mapping[str, CollisionModel | None],
    *,
    atomic_system: HeIAtomicSystem | None = None,
    magnetic_field_T: Iterable[float] = (0.0, 0.0, 1.0e-4),
    magnetic_field_frame=None,
    settings: SEESolverSettings | None = None,
    line_of_sight_world: Iterable[float] | None = None,
    include_zeeman: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """Evaluate named collision cases at identical radiation/field conditions."""
    if not isinstance(cases, Mapping) or not cases:
        raise ValueError(
            "cases must be a non-empty mapping of label -> CollisionModel|None"
        )
    system = atomic_system or HeIAtomicSystem.load_default()
    base_settings = settings or SEESolverSettings()
    records: list[dict[str, Any]] = []
    for label, model in cases.items():
        if model is not None and not isinstance(model, CollisionModel):
            raise ValueError(f"case {label!r} is not a CollisionModel or None")
        case_settings = replace(
            base_settings,
            collision_model="explicit_rates" if model is not None else "none",
        )
        result = calculate_magnetic_interaction(
            radiation,
            atomic_system=system,
            magnetic_field_T=magnetic_field_T,
            magnetic_field_frame=magnetic_field_frame,
            collisions=model,
            settings=case_settings,
            line_of_sight_world=line_of_sight_world,
            compute_zeeman=include_zeeman,
            **kwargs,
        )
        records.append(_case_record(label, result))

    # Relative sensitivity compared with a zero-collisions case if present.
    baseline = next((r for r in records if r["case_id"] == "zero_collisions"), None)
    if baseline is None:
        baseline = records[0]
    base_lower = baseline["lower_alignment_K2_norm"]
    base_upper = baseline["upper_alignment_K2_K3_K4_norm"]
    for rec in records:
        rec["relative_to_baseline_label"] = baseline["case_id"]
        rec["lower_alignment_K2_ratio_to_baseline"] = (
            float(rec["lower_alignment_K2_norm"] / base_lower)
            if base_lower > 1e-15
            else None
        )
        rec["upper_alignment_ratio_to_baseline"] = (
            float(rec["upper_alignment_K2_K3_K4_norm"] / base_upper)
            if base_upper > 1e-15
            else None
        )
    return {
        "schema_version": "1.0",
        "calculation_date": "2026-12-24",
        "case_count": len(records),
        "records": records,
        "baseline_used_for_ratios": baseline["case_id"],
        "scientific_caveat": (
            "Sensitivity-assumed rates are controlled test inputs, not experimentally "
            "established rates. Acquired O20 spin-exchange rates are order-of-magnitude "
            "and rank-independent approximations. Missing channels remain listed."
        ),
    }


def scan_depolarization_rate_multipliers(
    radiation,
    rate_multipliers: Iterable[float] = (0.0, 0.01, 0.1, 1.0, 10.0, 100.0),
    *,
    atomic_system: HeIAtomicSystem | None = None,
    term_key: str = "lower",
    J: float = 1.0,
    K: int = 2,
    base_rate_s_inv: float | None = None,
    magnetic_field_T: Iterable[float] = (0.0, 0.0, 1.0e-4),
    magnetic_field_frame=None,
    settings: SEESolverSettings | None = None,
    line_of_sight_world: Iterable[float] | None = None,
    include_zeeman: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """Controlled depolarization scan: rate = multiplier * explicit base rate.

    If ``base_rate_s_inv`` is omitted, the base is the radiative pumping rate
    of the lower 2^3S level computed from the supplied radiation (EQ-012);
    dimensionless multipliers then make the scan scale physically interpretable
    while the assumed rates remain explicitly synthetic sensitivity inputs.
    """
    system = atomic_system or HeIAtomicSystem.load_default()
    base_settings = settings or SEESolverSettings()
    multipliers = [float(m) for m in rate_multipliers]
    if not multipliers or any((not math.isfinite(m)) or m < 0.0 for m in multipliers):
        raise ValueError("rate_multipliers must be non-negative finite values")
    if base_rate_s_inv is None:
        base_info = radiative_pumping_rate_lower_s_inv(
            radiation, system, settings=base_settings
        )
        base_rate = float(base_info["rate_s_inv"])
        base_source = (
            "radiative pumping rate R_pump,l computed from supplied radiation (EQ-012)"
        )
    else:
        base_rate = float(base_rate_s_inv)
        base_info = None
        base_source = "explicit base_rate_s_inv supplied by caller"
    if not math.isfinite(base_rate) or base_rate <= 0.0:
        raise ValueError(
            "base depolarization rate must be > 0 (or supply nonzero radiation for EQ-012)"
        )
    cases: dict[str, CollisionModel | None] = {}
    extras: dict[str, dict[str, Any]] = {}
    for m in multipliers:
        rate = m * base_rate
        if m == 0.0:
            label = "zero_collisions"
            cases[label] = None
            extras[label] = {
                "rate_multiplier": 0.0,
                "assumed_depolarization_rate_s_inv": 0.0,
            }
            continue
        label = f"multiplier_{m:g}"
        model = build_depolarization_model(
            {(term_key, float(J), int(K)): rate},
            quality="sensitivity_assumed",
            source=(
                "Controlled magnetic/collision stage sensitivity scan: depolarization rate = "
                f"{m:g} * base rate ({base_source}); ASSUMED, not experimentally established"
            ),
            allow_partial=True,
            allow_sensitivity_assumed=True,
            partial_scope_note=(
                "Only one sensitivity-assumed rank-specific depolarization rate is "
                "active; all other collision channels omitted/missing."
            ),
            assumptions=(
                "Controlled sensitivity input only; not a measured or published rate.",
                f"Rate applied to {term_key} J={J:g} K={K} only.",
            ),
        )
        cases[label] = model
        extras[label] = {
            "rate_multiplier": float(m),
            "assumed_depolarization_rate_s_inv": float(rate),
            "rate_over_base": float(m),
        }
    results = compare_collision_cases(
        radiation,
        cases,
        atomic_system=system,
        magnetic_field_T=magnetic_field_T,
        magnetic_field_frame=magnetic_field_frame,
        settings=base_settings,
        line_of_sight_world=line_of_sight_world,
        include_zeeman=include_zeeman,
        **kwargs,
    )
    for rec in results["records"]:
        rec.update(extras[rec["case_id"]])
    results["scan_type"] = "depolarization_rate_multipliers"
    results["target"] = {"term_key": term_key, "J": J, "K": K}
    results["base_rate_s_inv"] = float(base_rate)
    results["base_rate_source"] = base_source
    results["base_rate_details"] = base_info
    results["rate_multipliers"] = multipliers
    results["note"] = (
        "All nonzero rates in this scan are sensitivity-assumed controlled inputs, "
        "not experimentally established collision rates; zero_collisions is the "
        "radiation/SEE stage collision-free baseline."
    )
    return results


def scan_electron_density_depolarization(
    radiation,
    electron_densities_cm3: Iterable[float] = (0.0, 1.0e8, 1.0e9, 1.0e10, 1.0e11),
    *,
    atomic_system: HeIAtomicSystem | None = None,
    ranks: Iterable[int] = (1, 2),
    magnetic_field_T: Iterable[float] = (0.0, 0.0, 1.0e-4),
    magnetic_field_frame=None,
    settings: SEESolverSettings | None = None,
    line_of_sight_world: Iterable[float] | None = None,
    include_zeeman: bool = False,
    catalog=None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Density scan using the acquired O20 electron spin-exchange estimate.

    The numerical prefactor is the published order-of-magnitude estimate
    R=7e-7 cm^3 s^-1 applied rank-independently to the lower 2^3S K>0
    coherences.  It is not a rank-resolved or experimentally established rate.
    """
    system = atomic_system or HeIAtomicSystem.load_default()
    cat = catalog or load_acquired_collision_catalog()
    densities = [float(n) for n in electron_densities_cm3]
    if not densities or any((not math.isfinite(n)) or n < 0.0 for n in densities):
        raise ValueError("electron densities must be non-negative finite values")
    cases: dict[str, CollisionModel | None] = {}
    extras: dict[str, dict[str, Any]] = {}
    for n_e in densities:
        if n_e == 0.0:
            label = "zero_collisions"
            cases[label] = None
            extras[label] = {
                "electron_density_cm-3": 0.0,
                "depolarization_rate_s_inv": 0.0,
            }
            continue
        label = f"ne_{n_e:.3g}_cm-3"
        model = build_electron_spin_exchange_depolarization_model(
            n_e,
            catalog=cat,
            ranks=ranks,
            allow_partial=True,
        )
        cases[label] = model
        rec = cat.get("R_e_spin_exchange_He2S3")
        rate = float(rec.raw_value) * n_e  # cm^3 s^-1 * cm^-3 = s^-1
        extras[label] = {
            "electron_density_cm-3": n_e,
            "depolarization_rate_s_inv": rate,
            "rate_formula": "n_e * 7e-7 cm^3 s^-1 (O20 order-of-magnitude estimate)",
        }
    results = compare_collision_cases(
        radiation,
        cases,
        atomic_system=system,
        magnetic_field_T=magnetic_field_T,
        magnetic_field_frame=magnetic_field_frame,
        settings=settings,
        line_of_sight_world=line_of_sight_world,
        include_zeeman=include_zeeman,
        **kwargs,
    )
    for rec in results["records"]:
        rec.update(extras[rec["case_id"]])
    results["scan_type"] = "electron_density_depolarization"
    results["electron_densities_cm-3"] = densities
    results["collision_catalog_provenance"] = cat.provenance
    results["note"] = (
        "Uses acquired O20 order-of-magnitude electron spin-exchange estimate "
        "R=7e-7 cm^3 s^-1, applied rank-independently to lower K>0 tensors; "
        "not rank-resolved and not experimentally established. All omitted "
        "collision channels remain missing."
    )
    return results
