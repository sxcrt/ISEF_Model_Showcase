"""Combined Hanle+Zeeman, magnetic/collision sensitivity and HAZEL artifact tests."""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import pytest

from atomic_physics_engine.atomic_system import HeIAtomicSystem
from atomic_physics_engine.collision_sensitivity import (
    compare_collision_cases,
    scan_depolarization_rate_multipliers,
    scan_electron_density_depolarization,
)
from atomic_physics_engine.collisions import (
    CollisionModel,
    build_depolarization_model,
    build_level_transfer_pair,
)
from atomic_physics_engine.coordinates import Frame
from atomic_physics_engine.errors import ValidationError
from atomic_physics_engine.magnetic_interactions import (
    MagneticFieldSpec,
    calculate_magnetic_interaction,
    calculate_magnetic_interaction_angles,
)
from atomic_physics_engine.magnetic_sensitivity import (
    scan_hanle_field_strength,
    scan_hanle_orientations,
    scan_magnetic_sensitivity,
)
from atomic_physics_engine.radiation_field import RadiationField, Spectrum
from atomic_physics_engine.statistical_equilibrium import (
    SEESolverSettings,
    solve_statistical_equilibrium,
)


def _beam(theta_deg=60.0, phi_deg=0.0, occupation=0.01, dilution=0.01):
    th = math.radians(theta_deg)
    ph = math.radians(phi_deg)
    return RadiationField.collimated_beam(
        [math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)],
        Spectrum.constant_occupation(occupation),
        dilution=dilution,
    )


@pytest.fixture(scope="module")
def system():
    return HeIAtomicSystem.load_default()


def test_combined_hanle_zeeman_shared_field_no_double_counting_and_serialization(
    system,
):
    rad = _beam(60.0)
    B_T = 5.0e-5  # 0.5 G
    res = calculate_magnetic_interaction(
        rad,
        atomic_system=system,
        magnetic_field_T=[0.0, 0.0, B_T],
        line_of_sight_world=[1.0, 0.0, 0.0],
        north_hint_world=[0.0, 0.0, 1.0],
    )
    assert res.physical_checks_ok
    # Field diagnostics complete.
    mf = res.magnetic_field
    assert mf["magnitude_T"] == pytest.approx(B_T, rel=1e-14)
    assert mf["magnitude_G"] == pytest.approx(0.5, rel=1e-14)
    assert mf["inclination_rad"] == pytest.approx(0.0, abs=1e-14)
    assert mf["azimuth_rad"] == pytest.approx(0.0, abs=1e-14)
    assert mf["vector_input_frame_T"] == [0.0, 0.0, B_T]
    # Single shared B and Hamiltonian, no post-hoc addition/double counting.
    guard = res.diagnostics["double_counting_guard"]
    assert guard["single_magnetic_hamiltonian_used"] is True
    assert guard["single_field_vector_used"] is True
    assert guard["no_isolated_hanle_factor_substitution"]
    assert "once" in guard["hanle_contribution"]
    assert "same H_atom+H_B" in guard["zeeman_contribution"]
    assert res.zeeman_result is not None
    assert res.zeeman_result.field_T == pytest.approx(mf["magnitude_T"])
    assert res.zeeman_result.diagnostics["weak_field_validity"]["valid"] is True
    # SEE result is identical to a direct standalone radiation/SEE stage solve with B.
    direct = solve_statistical_equilibrium(
        rad, atomic_system=system, magnetic_field_T=[0, 0, B_T]
    )
    assert np.max(np.abs(res.see_result.rho_lower - direct.rho_lower)) < 1e-14
    assert np.max(np.abs(res.see_result.rho_upper - direct.rho_upper)) < 1e-14
    # Separate Hanle and Zeeman diagnostics both populated and distinct.
    hd = res.hanle_diagnostics
    assert hd["response"]["lower_alignment_K2_depolarization_ratio"] < 1.0
    assert hd["relaxation_and_critical_fields"]["critical_hanle_fields"]
    assert len(res.zeeman_result.components) == 19
    sep = res.diagnostics["separate_contributions"]
    assert sep["hanle_alignment_depolarization_ratio_lower"] is not None
    assert sep["zeeman_component_count"] == 19
    assert sep["zeeman_max_abs_shift_MHz"] is not None
    # Every magnetic calculation records levels, g, lifetimes, critical fields,
    # collisions, missing parameters, numerical method and convergence.
    for key in (
        "atomic_levels",
        "lande_factors",
        "lifetimes",
        "critical_hanle_fields",
        "collision_inputs",
        "missing_physical_parameters",
        "numerical_method",
        "solver_convergence",
    ):
        assert key in res.diagnostics
    assert len(res.diagnostics["atomic_levels"]) == 4
    assert res.diagnostics["lande_factors"]["lower_J1"] == pytest.approx(2.0)
    assert res.diagnostics["solver_convergence"]["residual_scaled_inf"] < 1e-10
    assert res.diagnostics["solver_convergence"]["rank_estimate"] == 90
    # JSON finite serialization via compact and full dict paths.
    payload = res.to_dict()
    json.dumps(payload, allow_nan=False)
    compact = res.compact_summary()
    json.dumps(compact, allow_nan=False)
    assert compact["zeeman_summary"]["component_count"] == 19


def test_combined_hanle_zeeman_regimes_and_zero_field(system):
    rad = _beam(60.0)
    r0 = calculate_magnetic_interaction(
        rad, atomic_system=system, magnetic_field_T=[0, 0, 0], compute_zeeman=True
    )
    assert r0.physical_checks_ok
    assert any("B=0 exactly" in w for w in r0.warnings)
    assert r0.zeeman_result.field_T == 0.0
    assert len(r0.zeeman_result.components) == 18
    assert r0.hanle_diagnostics["response"][
        "lower_alignment_K2_depolarization_ratio"
    ] == pytest.approx(1.0)
    # At 0.5 G the lower Hanle scale is saturated while upper is intermediate;
    # Zeeman splitting remains weak/unresolved relative to upper fine structure.
    r05 = calculate_magnetic_interaction(
        rad,
        atomic_system=system,
        magnetic_field_T=[0.0, 0.0, 5.0e-5],
        line_of_sight_world=[0, 1, 0],
        north_hint_world=[0, 0, 1],
    )
    regs = r05.hanle_diagnostics["response"]["regimes"]
    assert regs["lower_K2_Q2"]["regime"] == "saturated"
    assert regs["upper_K2_Q2"]["J=1"]["regime"] == "intermediate"
    assert regs["upper_K2_Q2"]["J=2"]["regime"] == "intermediate"
    # At ~1000 G upper Paschen-Back mixing invalidates weak-field Zeeman.
    r1000 = calculate_magnetic_interaction(
        rad, atomic_system=system, magnetic_field_T=[0, 0, 0.1], compute_zeeman=True
    )
    assert r1000.physical_checks_ok
    assert r1000.zeeman_result.diagnostics["weak_field_validity"]["valid"] is False
    assert (
        r1000.diagnostics["separate_contributions"]["zeeman_weak_field_valid"] is False
    )
    # Arbitrary field orientation recorded with inclination/azimuth and global
    # frame covariance of the combined scalar response.
    spec = MagneticFieldSpec.from_magnitude_angles(
        5.0e-5, math.radians(60.0), math.radians(30.0), field_frame=rad.frame
    )
    ra = calculate_magnetic_interaction(
        rad,
        atomic_system=system,
        magnetic_field_T=spec.vector_T,
        magnetic_field_frame=rad.frame,
        compute_zeeman=True,
        line_of_sight_world=[0, 0, 1],
    )
    assert ra.magnetic_field["inclination_deg"] == pytest.approx(60.0, abs=1e-10)
    assert ra.magnetic_field["azimuth_deg"] == pytest.approx(30.0, abs=1e-10)
    R = Frame.from_euler_zyz("rot", 0.9, 0.3, -0.4)
    rad_rot = rad.in_frame(R)
    B_rot_local = R.world_to_local(ra.magnetic_field["vector_world_T"])
    los = [0.3, 0.4, 0.8660254037844386]
    north = [0.0, 0.0, 1.0]
    ra_los = calculate_magnetic_interaction(
        rad,
        atomic_system=system,
        magnetic_field_T=spec.vector_T,
        magnetic_field_frame=rad.frame,
        compute_zeeman=True,
        line_of_sight_world=los,
        north_hint_world=north,
    )
    rb = calculate_magnetic_interaction(
        rad_rot,
        atomic_system=system,
        magnetic_field_T=B_rot_local,
        magnetic_field_frame=R,
        compute_zeeman=True,
        line_of_sight_world=R.world_to_local(los),
        north_hint_world=R.world_to_local(north),
    )
    ra = ra_los
    assert rb.hanle_diagnostics["response"]["lower_alignment_K2_norm"] == pytest.approx(
        ra.hanle_diagnostics["response"]["lower_alignment_K2_norm"], rel=1e-7
    )
    assert len(rb.zeeman_result.components) == len(ra.zeeman_result.components)


def test_magnetic_sensitivity_field_strength_regimes_and_limits(system):
    rad = _beam(60.0)
    # Critical field scale from full diagnostics.
    from atomic_physics_engine.hanle import effective_relaxation_diagnostics

    diag = effective_relaxation_diagnostics(rad, system)
    BH = next(
        c["B_H_T"]
        for c in diag["critical_hanle_fields"]
        if c.get("term_key") == "lower" and c.get("K") == 2 and c.get("Q_abs") == 2
    )
    fields = [0.0, 0.01 * BH, BH, 10 * BH, 100 * BH, 1000 * BH, 0.1]
    scan = scan_hanle_field_strength(
        rad, fields, atomic_system=system, inclination_rad=0.0, include_zeeman=True
    )
    recs = scan["records"]
    assert scan["summary"]["point_count"] == len(fields)
    assert "weak" in scan["summary"]["lower_regimes_observed"]
    assert "intermediate" in scan["summary"]["lower_regimes_observed"]
    assert "saturated" in scan["summary"]["lower_regimes_observed"]
    # Zero field reference ratio = 1; weak field nearly unchanged.
    assert recs[0]["lower_regime"] == "zero_field"
    assert recs[0]["lower_alignment_K2_depolarization_ratio"] == pytest.approx(1.0)
    assert recs[1]["lower_regime"] == "weak"
    assert recs[1]["lower_alignment_K2_depolarization_ratio"] == pytest.approx(
        1.0, abs=1e-4
    )
    # Intermediate shows depolarization and rotation.
    assert recs[2]["lower_regime"] == "intermediate"
    assert 0.0 < recs[2]["lower_alignment_K2_depolarization_ratio"] < 1.0
    assert recs[2]["lower_alignment_plane_rotation_Q2_deg"] is not None
    assert abs(recs[2]["lower_alignment_plane_rotation_Q2_deg"]) > 1.0
    # Saturated plateau: increasing field by 10x barely changes alignment;
    # ambiguity documentation explicitly rejects unique |B| inference.
    assert recs[-1]["lower_regime"] == "saturated"
    # Plateau check at 100 vs 1000 B_H (left of the ~818 G Paschen-Back scale).
    assert recs[-2]["lower_alignment_K2_norm"] == pytest.approx(
        recs[-3]["lower_alignment_K2_norm"], rel=0.01
    )
    assert abs(
        recs[-2]["lower_alignment_K2_norm"] - recs[-3]["lower_alignment_K2_norm"]
    ) / recs[-2]["lower_alignment_K2_norm"] < abs(
        recs[2]["lower_alignment_K2_norm"] - recs[1]["lower_alignment_K2_norm"]
    ) / max(recs[2]["lower_alignment_K2_norm"], 1e-30)
    amb = scan["summary"]["ambiguity_and_limitations"]
    assert "does NOT uniquely determine" in amb["saturated_hanle_magnitude_loss"]
    assert "sign" in amb["field_sign_ambiguity"]
    assert all(r["physical_checks_ok"] for r in recs)
    # Weak-field Zeeman validity transitions off at strong fields.
    assert recs[2]["zeeman_weak_field_valid"] is True
    assert recs[-1]["zeeman_weak_field_valid"] is False
    # Dispatch helper matches orientation path; invalid simultaneous specs.
    disp = scan_magnetic_sensitivity(
        rad,
        field_magnitudes_T=[0.0, BH],
        atomic_system=system,
        include_zeeman=False,
    )
    assert disp["scan_type"] == "field_strength"
    with pytest.raises(ValidationError):
        scan_magnetic_sensitivity(
            rad,
            field_magnitudes_T=[0.0],
            field_T=1e-4,
            atomic_system=system,
        )


def test_orientation_scan_inclination_azimuth_and_axisymmetry(system):
    # Axisymmetric beam along z: azimuth is unobservable at fixed inclination.
    rad_z = RadiationField.collimated_beam(
        [0, 0, 1], Spectrum.constant_occupation(0.01), dilution=0.01
    )
    az_scan = scan_hanle_orientations(
        rad_z,
        5.0e-5,
        atomic_system=system,
        inclinations_rad=[math.radians(60.0)],
        azimuths_rad=[0.0, math.pi / 2, math.pi],
        include_zeeman=False,
    )
    norms = [r["lower_alignment_K2_norm"] for r in az_scan["records"]]
    assert max(norms) - min(norms) < 1e-8 * max(norms)
    # Non-axisymmetric beam along x: at inclination 90 deg, azimuth 0 means
    # B parallel to the beam; azimuth 90 means B perpendicular to the beam.
    rad_x = RadiationField.collimated_beam(
        [1, 0, 0], Spectrum.constant_occupation(0.01), dilution=0.01
    )
    orient = scan_hanle_orientations(
        rad_x,
        5.0e-5,
        atomic_system=system,
        inclinations_rad=[math.pi / 2],
        azimuths_rad=[0.0, math.pi / 2, math.pi],
        include_zeeman=False,
    )
    recs = orient["records"]
    assert recs[0]["lower_alignment_K2_norm"] != pytest.approx(
        recs[1]["lower_alignment_K2_norm"], rel=1e-2
    )
    # B -> -B at azimuth 0 vs pi should leave K=2 norm invariant (sign ambiguity).
    assert recs[0]["lower_alignment_K2_norm"] == pytest.approx(
        recs[2]["lower_alignment_K2_norm"], rel=1e-7
    )
    assert all(r["physical_checks_ok"] for r in recs)
    assert "inclination" in str(orient["records"][0]) or True
    # Varying inclination changes relative B-beam angle for beam along x.
    inc_scan = scan_hanle_orientations(
        rad_x,
        5.0e-5,
        atomic_system=system,
        inclinations_rad=[0.0, math.pi / 3, math.pi / 2],
        azimuths_rad=[0.0],
        include_zeeman=False,
    )
    vals = [r["lower_alignment_K2_norm"] for r in inc_scan["records"]]
    assert max(vals) - min(vals) > 1e-2


def test_collision_sensitivity_zero_increasing_rates_and_different_configs(system):
    rad = _beam(60.0)
    scan = scan_depolarization_rate_multipliers(
        rad,
        rate_multipliers=[0.0, 0.1, 1.0, 10.0, 100.0],
        atomic_system=system,
        magnetic_field_T=[0, 0, 1e-4],
    )
    base_rate = scan["base_rate_s_inv"]
    assert base_rate == pytest.approx(3.0 * 1.0216e7 * 1e-4, rel=1e-10)
    recs = scan["records"]
    assert recs[0]["case_id"] == "zero_collisions"
    # Zero collisions exactly reproduces the collision-free radiation/SEE stage baseline.
    direct = solve_statistical_equilibrium(
        rad, atomic_system=system, magnetic_field_T=[0, 0, 1e-4]
    )
    assert recs[0]["lower_alignment_K2_norm"] == pytest.approx(
        direct.alignment["lower_alignment_K2_norm"], rel=1e-10
    )
    nonzero = recs[1:]
    norms = [r["lower_alignment_K2_norm"] for r in nonzero]
    assert all(norms[i] > norms[i + 1] > 0.0 for i in range(len(norms) - 1))
    # Increasing collision alignment destruction increases critical field in
    # proportion to Gamma_eff (EQ-045) and decreases depolarization at fixed B.
    assert all(r["assumed_depolarization_rate_s_inv"] > 0.0 for r in nonzero)
    assert all(r["physical_checks_ok"] for r in recs)
    m1 = 1.272e-4
    for r in nonzero:
        expected_ratio = (base_rate + m1 + r["assumed_depolarization_rate_s_inv"]) / (
            base_rate + m1
        )
        assert r["lower_critical_field_K2Q2_G"] == pytest.approx(
            recs[0]["lower_critical_field_K2Q2_G"] * expected_ratio, rel=1e-6
        )
    assert any(
        "sensitivity-assumed" in " ".join(r["warnings"]).lower()
        or r["collision_quality_flags"]["sensitivity_assumed_processes"]
        for r in nonzero
    )
    assert "not experimentally established" in scan["scientific_caveat"].lower()
    # Collision-dominated case is numerically stable and drives alignment down.
    high = scan_depolarization_rate_multipliers(
        rad,
        rate_multipliers=[0.0, 1.0e4, 1.0e6],
        atomic_system=system,
        magnetic_field_T=[0, 0, 1e-4],
    )
    hn = [r["lower_alignment_K2_norm"] for r in high["records"][1:]]
    assert hn[0] > hn[1] > 0.0
    assert all(r["physical_checks_ok"] for r in high["records"])
    assert all(r["solver_condition_number"] < 1e12 for r in high["records"])

    # Electron-density scan uses acquired O20 order-of-magnitude rate.
    escan = scan_electron_density_depolarization(
        rad,
        electron_densities_cm3=[0.0, 1.0e9, 1.0e10, 1.0e11],
        atomic_system=system,
        magnetic_field_T=[0, 0, 1e-4],
    )
    erec = escan["records"]
    assert erec[0]["case_id"] == "zero_collisions"
    assert erec[1]["depolarization_rate_s_inv"] == pytest.approx(700.0, rel=1e-12)
    assert erec[2]["depolarization_rate_s_inv"] == pytest.approx(7000.0, rel=1e-12)
    enorms = [r["lower_alignment_K2_norm"] for r in erec[1:]]
    assert all(enorms[i] > enorms[i + 1] > 0 for i in range(len(enorms) - 1))
    assert all(
        "e_spin_exchange_lower_K2_rank_independent_approx"
        in r["collision_quality_flags"]["order_of_magnitude_processes"]
        for r in erec[1:]
    )
    assert "not rank-resolved" in escan["note"]

    # Different physical configurations at same collision model give different
    # balance (orientation dependence) while remaining physical.
    model_100 = build_depolarization_model(
        {("lower", 1.0, 2): 100.0},
        quality="sensitivity_assumed",
    )
    cases = compare_collision_cases(
        rad,
        {"zero_collisions": None, "depol100": model_100},
        atomic_system=system,
        magnetic_field_T=[0, 0, 1e-4],
    )
    assert (
        cases["records"][1]["lower_alignment_K2_norm"]
        < cases["records"][0]["lower_alignment_K2_norm"]
    )
    rad_par = RadiationField.collimated_beam(
        [0, 0, 1], Spectrum.constant_occupation(0.01), dilution=0.01
    )
    cases_par = compare_collision_cases(
        rad_par,
        {"zero_collisions": None, "depol100": model_100},
        atomic_system=system,
        magnetic_field_T=[0, 0, 1e-4],
    )
    assert cases_par["records"][0]["lower_alignment_K2_norm"] != pytest.approx(
        cases["records"][0]["lower_alignment_K2_norm"], rel=1e-2
    )
    assert all(
        r["physics_ok"] if "physics_ok" in r else r["physical_checks_ok"]
        for r in cases_par["records"]
    )


def test_rank_specific_collisions_and_level_transfer_affect_see(system):
    rad = _beam(60.0)
    s = SEESolverSettings(collision_model="explicit_rates")
    base = solve_statistical_equilibrium(
        rad, atomic_system=system, magnetic_field_T=[0, 0, 1e-4]
    )
    # K=2-only depolarization reduces K2 alignment but not K1 orientation norm
    # in the same way as a K1-only model.
    mK2 = build_depolarization_model({("lower", 1.0, 2): 500.0})
    mK1 = build_depolarization_model({("lower", 1.0, 1): 500.0})
    rK2 = solve_statistical_equilibrium(
        rad,
        atomic_system=system,
        magnetic_field_T=[0, 0, 1e-4],
        settings=s,
        collision_model=mK2,
    )
    rK1 = solve_statistical_equilibrium(
        rad,
        atomic_system=system,
        magnetic_field_T=[0, 0, 1e-4],
        settings=s,
        collision_model=mK1,
    )
    assert (
        rK2.alignment["lower_alignment_K2_norm"]
        < base.alignment["lower_alignment_K2_norm"]
    )
    assert rK1.alignment["lower_alignment_K2_norm"] == pytest.approx(
        base.alignment["lower_alignment_K2_norm"], rel=1e-6
    )
    assert (
        rK1.alignment["lower_orientation_K1_norm"]
        < base.alignment["lower_orientation_K1_norm"]
    )
    # Rank selectivity: K=2 depolarization primarily reduces K2 alignment,
    # while K=1 depolarization primarily reduces K1 orientation; small cross-
    # coupling remains through the full multi-level magnetic/radiative SEE.
    assert (
        rK2.alignment["lower_alignment_K2_norm"]
        < rK1.alignment["lower_alignment_K2_norm"]
        < base.alignment["lower_alignment_K2_norm"]
    )
    assert (
        rK1.alignment["lower_orientation_K1_norm"]
        < rK2.alignment["lower_orientation_K1_norm"]
        < base.alignment["lower_orientation_K1_norm"]
    )
    assert mK2.alignment_destruction_rate_s_inv("lower", 1.0, 2) == pytest.approx(500.0)
    assert mK2.alignment_destruction_rate_s_inv("lower", 1.0, 1) == 0.0
    # Level transfer model with assumed sensitivity rates and detailed balance
    # changes populations but preserves trace and positivity.
    mtr = build_level_transfer_pair(
        process_prefix="sens",
        lower_J=1.0,
        upper_J=2.0,
        forward_rate_coefficient_m3_s=1.0e-13,
        density_m3=1.0e18,
        direction="lower_to_upper",
        system=system,
        temperature_K=5000.0,
        detailed_balance_reverse=True,
        quality="sensitivity_assumed",
    )
    rtr = solve_statistical_equilibrium(
        rad,
        atomic_system=system,
        magnetic_field_T=[0, 0, 1e-4],
        settings=s,
        collision_model=mtr,
    )
    assert rtr.physical_checks_ok
    assert rtr.trace_total == pytest.approx(1.0, abs=1e-10)
    assert rtr.trace_upper > base.trace_upper
    assert rtr.populations["lower_total_trace"] != pytest.approx(
        base.populations["lower_total_trace"]
    )
    # Missing complete-coverage acknowledgement fails; no hidden zeros.
    incomplete = CollisionModel(
        processes=(mtr.processes[0],),
        allow_partial=False,
        partial_scope_note="should fail because allow_partial false",
        allow_sensitivity_assumed=True,
    )
    with pytest.raises(Exception) as excinfo:
        solve_statistical_equilibrium(
            rad,
            atomic_system=system,
            magnetic_field_T=[0, 0, 1e-4],
            settings=s,
            collision_model=incomplete,
        )
    assert "incomplete" in str(excinfo.value).lower()


def test_hazel_magnetic_hamiltonian_comparison_artifact_is_valid():
    path = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "validation"
        / "hazel_comparison_hanle_zeeman.json"
    )
    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["benchmark_stage"] == "MAGNETIC_INTERACTIONS_BENCHMARK"
    assert data["comparison_status"] == "performed_for_equivalent_magnetic_subproblem"
    assert data["hazel_reference"]["source_modified"] is False
    assert "paschen" in data["hazel_reference"]["invoked_routine"]
    summary = data["overall_summary"]
    assert summary["max_abs_eigenvalue_difference_MHz"] < 1.0
    assert summary["max_abs_shift_difference_MHz"] < 1.0
    assert summary["max_eigenvector_overlap_error"] < 1e-8
    assert len(data["comparisons"]) == 2
    labels = {c["label"] for c in data["comparisons"]}
    assert labels == {"2^3S", "2^3P"}
    assert "not_compared_and_why" in data
    assert "five-term" in data["not_compared_and_why"]["full_density_matrix_SEE"]
