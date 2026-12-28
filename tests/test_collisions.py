"""Collision catalogue, rate interface, superoperator and SEE integration tests."""

from __future__ import annotations

import json
import math
import numpy as np
import pytest

from atomic_physics_engine.atomic_system import HeIAtomicSystem
from atomic_physics_engine.collisions import (
    AlignmentTransferRate,
    CollisionModel,
    CollisionRate,
    DepolarizationRate,
    LevelTransferRate,
    acquired_metastable_m1_rate_s_inv,
    build_depolarization_model,
    build_electron_spin_exchange_depolarization_model,
    build_level_transfer_pair,
    collision_catalog_summary,
    detailed_balance_reverse_rate_coefficient,
    load_acquired_collision_catalog,
    resolve_rate_s_inv,
)
from atomic_physics_engine.constants import BOLTZMANN_CONSTANT
from atomic_physics_engine.density_matrix import block_to_tensors
from atomic_physics_engine.errors import (
    MissingCollisionDataError,
    MissingDataError,
    ValidationError,
)
from atomic_physics_engine.radiation_field import RadiationField, Spectrum
from atomic_physics_engine.statistical_equilibrium import (
    SEESolverSettings,
    solve_statistical_equilibrium,
)
from atomic_physics_engine.units import cm_to_joule


def _beam(theta_deg=60.0, occupation=0.01, dilution=0.01):
    th = math.radians(theta_deg)
    return RadiationField.collimated_beam(
        [math.sin(th), 0.0, math.cos(th)],
        Spectrum.constant_occupation(occupation),
        dilution=dilution,
    )


@pytest.fixture(scope="module")
def system():
    return HeIAtomicSystem.load_default()


def test_acquired_catalogue_preserves_values_units_quality_and_gaps():
    cat = load_acquired_collision_catalog()
    ids = {r.process_id for r in cat.records}
    assert {
        "q13a_triplet_to_singlet",
        "q31a_singlet_to_triplet",
        "q31b_singlet_to_triplet",
        "Q31_He2S3_H_associative_ionization",
        "A31_M1_radiative_decay",
        "R_e_spin_exchange_He2S3",
        "q_e_collisional_excitation_2S3_to_2P3",
        "R_He2S3_H_spin_exchange",
        "sigma_photoionization_He2S3_table",
        "alpha_radiative_recombination_table",
    } <= ids
    q13 = cat.get("q13a_triplet_to_singlet")
    assert q13.raw_value == pytest.approx(4.5e-20)
    assert q13.raw_unit == "cm^3 s^-1"
    assert q13.value_si == pytest.approx(4.5e-26, rel=1e-12)
    assert q13.unit_si == "m^3 s^-1"
    assert q13.quality == "published"
    re = cat.get("R_e_spin_exchange_He2S3")
    assert re.raw_value == pytest.approx(7.0e-7)
    assert re.value_si == pytest.approx(7.0e-13, rel=1e-12)
    assert re.quality == "derived_order_of_magnitude"
    m1 = cat.get("A31_M1_radiative_decay")
    assert m1.value_si == pytest.approx(1.272e-4, rel=1e-12)
    assert m1.unit_si == "s^-1"
    # Explicit gap preserved as missing, not replaced by a number.
    he_h = cat.get("R_He2S3_H_spin_exchange")
    assert he_h.missing is True
    assert he_h.value_si is None
    assert he_h.quality == "missing"
    for missing_id in (
        "R_He2S3_H_spin_exchange",
        "sigma_photoionization_He2S3_table",
        "alpha_radiative_recombination_table",
    ):
        assert cat.get(missing_id).missing is True
    q31 = cat.get("Q31_He2S3_H_associative_ionization")
    assert q31.quality == "published_order_of_magnitude"
    # Provenance hashes/file ids retained.
    prov = cat.provenance["table"]
    assert prov["file_id"] == 1001
    assert (
        prov["sha256"]
        == "1d3372b026f6ef28b737ebbbaaacc116ce34c7ddb7c17c5169661986c58ddc5d"
    )
    summary = collision_catalog_summary(cat)
    assert "R_He2S3_H_spin_exchange" in summary["missing_record_ids"]
    assert "q13a_triplet_to_singlet" in summary["available_record_ids"]
    rate, meta = acquired_metastable_m1_rate_s_inv(cat)
    assert rate == pytest.approx(1.272e-4, rel=1e-12)
    assert meta["process_id"] == "A31_M1_radiative_decay"


def test_collision_policy_no_silent_zero_missing_failures_and_flags(system):
    rad = _beam()
    # Settings policy.
    with pytest.raises(ValidationError):
        SEESolverSettings(collision_model="approximate")
    with pytest.raises(MissingCollisionDataError):
        solve_statistical_equilibrium(
            rad,
            atomic_system=system,
            settings=SEESolverSettings(collision_model="explicit_rates"),
        )
    with pytest.raises(ValidationError):
        solve_statistical_equilibrium(
            rad,
            atomic_system=system,
            settings=SEESolverSettings(collision_model="none"),
            collision_model=build_depolarization_model({("lower", 1.0, 2): 100.0}),
        )
    # Empty model refused.
    with pytest.raises(MissingCollisionDataError):
        CollisionModel().validate_for_solver(system)
    # Partial model requires explicit acknowledgement and note.
    with pytest.raises(MissingCollisionDataError):
        build_depolarization_model(
            {("lower", 1.0, 2): 100.0}, allow_partial=False
        ).validate_for_solver(system)
    with pytest.raises(ValidationError):
        build_depolarization_model(
            {("lower", 1.0, 2): 100.0},
            allow_partial=True,
            partial_scope_note=" ",
        )
    # Order-of-magnitude and sensitivity-assumed rates need explicit opt-in.
    oom = CollisionModel(
        processes=(
            DepolarizationRate(
                process_id="oom",
                term_key="lower",
                J=1.0,
                K=2,
                rate_s_inv=100.0,
                quality="published_order_of_magnitude",
            ),
        ),
        allow_partial=True,
        partial_scope_note="partial test",
        allow_order_of_magnitude=False,
        allow_rank_independent_approximation=False,
    )
    with pytest.raises(MissingCollisionDataError):
        oom.validate_for_solver(system)
    assumed = CollisionModel(
        processes=(
            DepolarizationRate(
                process_id="assumed",
                term_key="lower",
                J=1.0,
                K=2,
                rate_s_inv=100.0,
                quality="sensitivity_assumed",
            ),
        ),
        allow_partial=True,
        partial_scope_note="partial test",
        allow_sensitivity_assumed=False,
    )
    with pytest.raises(MissingCollisionDataError):
        assumed.validate_for_solver(system)
    # Rank-independent K=None requires explicit flag.
    rank_ind = CollisionModel(
        processes=(
            DepolarizationRate(
                process_id="rank_ind",
                term_key="lower",
                J=1.0,
                K=None,
                rate_s_inv=100.0,
                quality="user_supplied",
                rank_independent_approximation=True,
            ),
        ),
        allow_partial=True,
        partial_scope_note="partial",
        allow_rank_independent_approximation=False,
    )
    with pytest.raises(MissingCollisionDataError):
        rank_ind.validate_for_solver(system)
    # Missing process rate cannot be an active process.
    with pytest.raises(MissingCollisionDataError):
        DepolarizationRate(
            process_id="bad", term_key="lower", K=2, rate_s_inv=1.0, quality="missing"
        )
    # Zero/negative rates are rejected; no hidden zero.
    with pytest.raises(ValidationError):
        build_depolarization_model({("lower", 1.0, 2): 0.0})
    with pytest.raises(ValidationError):
        build_depolarization_model({("lower", 1.0, 2): -1.0})
    # A valid partial model with explicit flags elaborates all missing processes.
    valid = build_depolarization_model(
        {("lower", 1.0, 2): 100.0},
        quality="sensitivity_assumed",
        allow_partial=True,
        partial_scope_note="explicit partial test",
    )
    valid.validate_for_solver(system)
    desc = valid.describe(system)
    assert "rank_resolved_depolarization_lower_K1" in desc["missing_required_processes"]
    assert "rank_resolved_depolarization_upper_K2" in desc["missing_required_processes"]
    assert "photoionization_He2S3_2P3_table" in desc["missing_required_processes"]
    assert desc["quality_flags"]["sensitivity_assumed_processes"]
    assert "EQ-031" in desc["affected_equations"]


def test_collision_operator_rates_units_rank_effects_and_trace(system):
    # Unit resolution / detailed balance helpers.
    q = resolve_rate_s_inv(rate_coefficient_m3_s=2.0e-13, density_m3=1.0e18)
    assert q == pytest.approx(2.0e5, rel=1e-12)
    with pytest.raises(MissingCollisionDataError):
        resolve_rate_s_inv(rate_coefficient_m3_s=2.0e-13)
    with pytest.raises(ValidationError):
        resolve_rate_s_inv(
            rate_coefficient_m3_s=2.0e-13, density_m3=1e18, rate_s_inv=1.0
        )
    with pytest.raises(MissingCollisionDataError):
        resolve_rate_s_inv()
    # Detailed balance relation checked directly.
    q_rev = detailed_balance_reverse_rate_coefficient(
        1.0e-13,
        energy_i_J=0.0,
        energy_j_J=1.0e-19,
        g_i=3.0,
        g_j=5.0,
        temperature_K=5000.0,
    )
    expected = (
        (3.0 / 5.0) * 1.0e-13 * math.exp(1.0e-19 / (BOLTZMANN_CONSTANT.value * 5000.0))
    )
    assert q_rev == pytest.approx(expected, rel=1e-12)

    # Random Hermitian density-matrix blocks (not necessarily physical; linear
    # superoperator test).
    rng = np.random.default_rng(123)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho_l = (A + A.conj().T) / 2.0
    rho_u = np.zeros((9, 9), dtype=complex)

    # K=2 depolarization: L = -gamma P_K=2[rho], K=0,1 untouched, trace zero.
    gamma = 1234.5
    model2 = build_depolarization_model(
        {("lower", 1.0, 2): gamma}, quality="sensitivity_assumed"
    )
    dl, du = model2.apply(rho_l, rho_u, system)
    assert np.max(np.abs(du)) < 1e-30
    assert abs(np.trace(dl)) < 1e-10 * gamma
    Ms = [-1.0, 0.0, 1.0]
    t_rho = block_to_tensors(rho_l, 1.0, 1.0, Ms, Ms)
    t_dl = block_to_tensors(dl, 1.0, 1.0, Ms, Ms)
    for (K, Q), val in t_rho.items():
        if K == 2:
            assert t_dl[(K, Q)] == pytest.approx(-gamma * val, abs=1e-10 * gamma)
        else:
            assert abs(t_dl[(K, Q)]) < 1e-10 * gamma
    # K=1-only model leaves K=2 untouched: L has only K=1 components.
    model1 = build_depolarization_model(
        {("lower", 1.0, 1): gamma}, quality="sensitivity_assumed"
    )
    dl1, _ = model1.apply(rho_l, rho_u, system)
    t_dl1 = block_to_tensors(dl1, 1.0, 1.0, Ms, Ms)
    assert all(abs(t_dl1[(K, Q)]) > 0.0 for K in (1,) for Q in range(-K, K + 1))
    assert all(abs(t_dl1[(K, Q)]) < 1e-10 for K in (0, 2) for Q in range(-K, K + 1))

    # Alignment transfer K=2 from lower J=1 to upper J=2: trace conserved,
    # source loses K=2, target receives identical K,Q components, no K=0 gain.
    rate_x = 777.0
    xt = CollisionModel(
        processes=(
            AlignmentTransferRate(
                process_id="lower_to_upper_K2",
                source_term_key="lower",
                source_J1=1.0,
                source_J2=1.0,
                target_term_key="upper",
                target_J1=2.0,
                target_J2=2.0,
                K=2,
                rate_s_inv=rate_x,
                quality="sensitivity_assumed",
            ),
        ),
        allow_partial=True,
        partial_scope_note="alignment-transfer operator test",
        allow_sensitivity_assumed=True,
    )
    xt.validate_for_solver(system)
    dlx, dux = xt.apply(rho_l, rho_u, system)
    assert abs(np.trace(dlx) + np.trace(dux)) < 1e-10 * rate_x
    assert abs(np.trace(dlx)) < 1e-10 * rate_x
    t_dlx = block_to_tensors(dlx, 1.0, 1.0, Ms, Ms)
    idx2 = system.indices_for_level("upper", 2.0)
    M2 = [st.M for st in system.states_for("upper", 2.0)]
    t_dux = block_to_tensors(dux[np.ix_(idx2, idx2)], 2.0, 2.0, M2, M2)
    for (K, Q), val in t_rho.items():
        if K == 2:
            assert t_dlx[(K, Q)] == pytest.approx(-rate_x * val, abs=1e-10 * rate_x)
            assert t_dux[(K, Q)] == pytest.approx(+rate_x * val, abs=1e-10 * rate_x)
        else:
            assert abs(t_dlx[(K, Q)]) < 1e-10 * rate_x
            assert abs(t_dux[(K, Q)]) < 1e-10 * rate_x

    # Level transfer lower J=1 -> upper J=2: source removed completely,
    # target isotropic gain, trace conserved.
    tr_rate = 4321.0
    tr = CollisionModel(
        processes=(
            LevelTransferRate(
                process_id="lower_to_upper_J2",
                source_term_key="lower",
                source_J=1.0,
                target_term_key="upper",
                target_J=2.0,
                rate_s_inv=tr_rate,
                category="inelastic_excitation",
                quality="sensitivity_assumed",
            ),
        ),
        allow_partial=True,
        partial_scope_note="level transfer operator test",
        allow_sensitivity_assumed=True,
    )
    tr.validate_for_solver(system)
    dl_tr, du_tr = tr.apply(rho_l, rho_u, system)
    assert abs(np.trace(dl_tr) + np.trace(du_tr)) < 1e-9 * tr_rate
    assert np.max(np.abs(dl_tr + tr_rate * rho_l)) < 1e-10 * tr_rate
    gain_block = du_tr[np.ix_(idx2, idx2)]
    expected_gain = np.eye(5) * (tr_rate * np.trace(rho_l).real / 5.0)
    assert np.max(np.abs(gain_block - expected_gain)) < 1e-10 * tr_rate
    # External loss target None is trace-changing and flagged.
    ext = CollisionModel(
        processes=(
            LevelTransferRate(
                process_id="external_sink",
                source_term_key="lower",
                source_J=1.0,
                target_term_key=None,
                target_J=None,
                rate_s_inv=tr_rate,
                category="external_loss",
                quality="user_supplied",
            ),
        ),
        allow_partial=True,
        partial_scope_note="external loss operator test",
    )
    dl_e, du_e = ext.apply(rho_l, rho_u, system)
    assert abs(np.trace(dl_e) + tr_rate * np.trace(rho_l).real) < 1e-9 * tr_rate
    assert np.max(np.abs(du_e)) < 1e-30
    assert ext.trace_conserving is False
    # Elastic broadening records are stored, not applied to zero-width SEE.
    el = CollisionRate(
        process_id="elastic_test",
        category="broadening",
        rate_s_inv=1.0e8,
        quality="sensitivity_assumed",
    )
    m_el = CollisionModel(
        elastic_records=(el,),
        allow_partial=True,
        partial_scope_note="elastic record test",
        allow_sensitivity_assumed=True,
    )
    dl0, du0 = m_el.apply(rho_l, rho_u, system)
    assert np.max(np.abs(dl0)) < 1e-30 and np.max(np.abs(du0)) < 1e-30
    assert m_el.describe()["elastic_broadening_applied_to_zero_width_see"] is False


def test_collision_operator_detailed_balance_lte_limit(system):
    # Lower J=1 <-> upper J=2 pair with detailed-balance reverse rate.
    T = 5000.0
    q_f = 1.0e-13  # m^3 s^-1 lower -> upper
    density = 1.0e18
    model = build_level_transfer_pair(
        process_prefix="db_test",
        lower_J=1.0,
        upper_J=2.0,
        forward_rate_coefficient_m3_s=q_f,
        density_m3=density,
        direction="lower_to_upper",
        system=system,
        temperature_K=T,
        detailed_balance_reverse=True,
        quality="sensitivity_assumed",
        allow_partial=True,
    )
    assert len(model.processes) == 2
    # Use model energies directly.
    e_l = None
    for st in system.lower_states:
        e_l = cm_to_joule(st.energy_cm)
        break
    e_u = next(
        cm_to_joule(st.energy_cm)
        for st in system.upper_states
        if abs(st.J - 2.0) < 1e-9
    )
    ratio = (5.0 / 3.0) * math.exp(-(e_u - e_l) / (BOLTZMANN_CONSTANT.value * T))
    tr_l = 1.0
    tr_u = ratio
    rho_l = np.eye(3, dtype=complex) * tr_l / 3.0
    rho_u = np.zeros((9, 9), dtype=complex)
    idx2 = system.indices_for_level("upper", 2.0)
    block = np.eye(5, dtype=complex) * tr_u / 5.0
    rho_u[np.ix_(idx2, idx2)] = block
    dl, du = model.apply(rho_l, rho_u, system)
    # Net K=0 population transfer vanishes to numerical precision.
    assert abs(np.trace(dl)) < 1e-10 * tr_l
    assert abs(np.trace(du[np.ix_(idx2, idx2)])) < 1e-10 * tr_u
    assert np.max(np.abs(dl)) < 1e-10


def test_collision_see_integration_zero_collision_recovery_and_flags(system):
    rad = _beam()
    baseline = solve_statistical_equilibrium(
        rad, atomic_system=system, magnetic_field_T=[0, 0, 1e-4]
    )
    model = build_depolarization_model(
        {("lower", 1.0, 2): 300.0},
        quality="sensitivity_assumed",
        allow_partial=True,
    )
    settings = SEESolverSettings(collision_model="explicit_rates")
    res = solve_statistical_equilibrium(
        rad,
        atomic_system=system,
        magnetic_field_T=[0, 0, 1e-4],
        settings=settings,
        collision_model=model,
    )
    assert res.physical_checks_ok
    assert res.collision_summary["collision_model"] == "explicit_rates"
    assert res.collision_summary["model_id"] == "explicit_rank_depolarization"
    assert res.collision_summary["quality_flags"]["sensitivity_assumed_processes"]
    assert res.collision_summary["missing_required_processes"]
    assert res.radiation_summary["collision_model"] == "explicit_rates"
    assert res.missing_parameters["collision_model"] == "explicit_rates"
    assert (
        res.missing_parameters["dependencies"][
            "COL_rank_dependent_depolarization_2S3_2P3"
        ]["used_in_this_calculation"]
        is True
    )
    assert any("sensitivity-assumed" in w for w in res.warnings)
    assert any("partial" in w for w in res.warnings)
    assert (
        res.alignment["lower_alignment_K2_norm"]
        < baseline.alignment["lower_alignment_K2_norm"]
    )
    # Solver trace/positivity diagnostics remain valid.
    assert res.trace_total == pytest.approx(1.0, abs=1e-10)
    assert res.solver_diagnostics["positivity_ok"] is True
    assert res.solver_diagnostics["min_eigenvalue_global"] >= -1e-10
    # JSON serialization includes collision summary.
    payload = res.to_dict()
    assert payload["collision_summary"]["quality_flags"]
    raw = json.dumps(payload, allow_nan=False)
    assert "sensitivity_assumed" in raw
    # Rank-complete lower depolarization makes zero-radiation steady state
    # unique and isotropic (missing K=1 rate alone would leave a nullspace).
    zero = RadiationField.collimated_beam(
        [0, 0, 1], Spectrum.constant_occupation(0.0), dilution=0.1
    )
    m_both = build_depolarization_model(
        {("lower", 1.0, 1): 1e3, ("lower", 1.0, 2): 1e3},
        quality="sensitivity_assumed",
    )
    rz = solve_statistical_equilibrium(
        zero,
        atomic_system=system,
        settings=settings,
        collision_model=m_both,
    )
    pops = rz.lower_normalized_populations()
    assert all(v == pytest.approx(1.0 / 3.0, abs=1e-9) for v in pops.values())
    assert rz.trace_upper == pytest.approx(0.0, abs=1e-12)
    # Electron spin-exchange model flags acquisition quality/rank-independence.
    em = build_electron_spin_exchange_depolarization_model(1.0e10)
    d = em.describe()
    assert (
        "e_spin_exchange_lower_K2_rank_independent_approx"
        in d["quality_flags"]["order_of_magnitude_processes"]
    )
    assert (
        "e_spin_exchange_lower_K2_rank_independent_approx"
        in d["quality_flags"]["rank_independent_depolarization_processes"]
    )
    assert (
        "not rank-resolved"
        in " ".join(p["assumptions"][1] for p in d["processes"]).lower()
    )
    with pytest.raises(ValidationError):
        build_electron_spin_exchange_depolarization_model(0.0)
