"""Hanle-effect physics, sensitivity and diagnostic tests (magnetic/collision stage)."""

from __future__ import annotations

import math
import numpy as np
import pytest

from atomic_physics_engine.atomic_system import HeIAtomicSystem
from atomic_physics_engine.coordinates import Frame
from atomic_physics_engine.errors import ValidationError
from atomic_physics_engine.hanle import (
    classify_hanle_regime,
    critical_hanle_field_T,
    effective_relaxation_diagnostics,
    hanle_alignment_response,
    level_lifetimes,
    o20_regime_boundaries,
    radiative_pumping_rate_lower_s_inv,
)
from atomic_physics_engine.magnetic_interactions import (
    MagneticFieldSpec,
    calculate_magnetic_interaction,
    calculate_magnetic_interaction_angles,
)
from atomic_physics_engine.radiation_field import RadiationField, Spectrum
from atomic_physics_engine.statistical_equilibrium import SEESolverSettings


def _beam(theta_deg=60.0, phi_deg=0.0, occupation=0.01, dilution=0.01):
    th = math.radians(theta_deg)
    ph = math.radians(phi_deg)
    n = [
        math.sin(th) * math.cos(ph),
        math.sin(th) * math.sin(ph),
        math.cos(th),
    ]
    return RadiationField.collimated_beam(
        n, Spectrum.constant_occupation(occupation), dilution=dilution
    )


@pytest.fixture(scope="module")
def system():
    return HeIAtomicSystem.load_default()


def test_zero_field_weak_field_limits_and_field_sign_symmetry(system):
    rad = _beam(60.0)
    # Exact zero field: no Hanle rotation, reference response ratio 1.
    r0 = calculate_magnetic_interaction(
        rad, atomic_system=system, magnetic_field_T=[0, 0, 0], compute_zeeman=False
    )
    assert r0.physical_checks_ok
    resp0 = r0.hanle_diagnostics["response"]
    assert resp0["lower_alignment_K2_depolarization_ratio"] == pytest.approx(1.0)
    rot0 = resp0["lower_alignment_plane_rotation_Q2"]
    assert rot0["available"]
    assert abs(rot0["half_phase_linear_rotation_rad"]) < 1e-12
    assert resp0["regimes"]["lower_K2_Q2"]["regime"] == "zero_field"
    assert r0.magnetic_field["inclination_rad"] is None
    assert r0.magnetic_field["azimuth_rad"] is None

    # Lower critical field for this radiation ~0.087 mG; 1e-7 G is weak.
    B_weak_T = 1.0e-11  # 1e-7 G
    rw = calculate_magnetic_interaction(
        rad,
        atomic_system=system,
        magnetic_field_T=[0, 0, B_weak_T],
        compute_zeeman=False,
    )
    respw = rw.hanle_diagnostics["response"]
    assert respw["regimes"]["lower_K2_Q2"]["regime"] == "weak"
    assert respw["lower_alignment_K2_norm"] == pytest.approx(
        resp0["lower_alignment_K2_norm"], rel=1e-5
    )
    assert abs(respw["lower_alignment_K2_depolarization_ratio"] - 1.0) < 1e-5
    # Weak-field rotation is first order in B and finite.
    rotw = respw["lower_alignment_plane_rotation_Q2"]
    assert rotw["available"]
    assert 0.0 < abs(rotw["half_phase_linear_rotation_rad"]) < 1e-3

    # Pure K=2 lower alignment is invariant under B -> -B (sign ambiguity),
    # while orientation-like K=1 changes sign / magnitude accordingly.
    rp = calculate_magnetic_interaction(
        rad,
        atomic_system=system,
        magnetic_field_T=[0, 0, 1.0e-4],
        compute_zeeman=False,
    )
    rn = calculate_magnetic_interaction(
        rad,
        atomic_system=system,
        magnetic_field_T=[0, 0, -1.0e-4],
        compute_zeeman=False,
    )
    assert rp.hanle_diagnostics["response"]["lower_alignment_K2_norm"] == pytest.approx(
        rn.hanle_diagnostics["response"]["lower_alignment_K2_norm"], rel=1e-9, abs=1e-12
    )
    assert any("B -> -B" in w for w in rp.warnings)


def test_intermediate_hanle_depolarization_rotation_and_full_see_normativity(system):
    rad = _beam(60.0)
    diag = effective_relaxation_diagnostics(rad, system)
    cfs = diag["critical_hanle_fields"]
    lower_q2 = next(
        c
        for c in cfs
        if c.get("term_key") == "lower" and c.get("K") == 2 and c.get("Q_abs") == 2
    )
    BH = lower_q2["B_H_T"]
    # At B = B_H^lower(K=2,Q=2) the single-coherence diagnostic has |H|=1/sqrt2.
    res = calculate_magnetic_interaction(
        rad, atomic_system=system, magnetic_field_T=[0, 0, BH], compute_zeeman=False
    )
    resp = res.hanle_diagnostics["response"]
    reg = resp["regimes"]["lower_K2_Q2"]
    assert reg["regime"] == "intermediate"
    assert reg["ratio_B_over_BH"] == pytest.approx(1.0, rel=1e-6)
    assert reg["analytic_EQ043_modulus"] == pytest.approx(
        1.0 / math.sqrt(2.0), rel=1e-12
    )
    factor = resp["lower_analytic_EQ043_factor_at_Q2"]
    assert factor["modulus"] == pytest.approx(1.0 / math.sqrt(2.0), rel=1e-12)
    assert factor["imag"] < 0.0
    # Full SEE: lower alignment depolarizes, Q=2 coherence rotates/precesses,
    # and the alignment-plane diagnostic is nonzero; no isolated formula was
    # substituted for the density-matrix solution.
    assert 0.0 < resp["lower_alignment_K2_depolarization_ratio"] < 1.0
    assert resp["lower_alignment_K2_norm"] == pytest.approx(
        resp["lower_alignment_K2_depolarization_ratio"]
        * resp["lower_alignment_K2_norm_zero_field"]
    )
    rot = resp["lower_alignment_plane_rotation_Q2"]
    assert rot["available"]
    assert abs(rot["half_phase_linear_rotation_rad"]) > 0.05
    assert abs(rot["half_phase_linear_rotation_rad"]) < math.pi / 2.0
    # Q=2 coherence imaginary part must be nonzero in the magnetic frame.
    assert abs(resp["lower_rho22"]["imag"]) > 1e-4
    # Full M2-A result is not exactly the isolated EQ-043 factor (source and
    # upper-level coupling retained); quantify rather than hide the difference.
    assert abs(rot["half_phase_linear_rotation_rad"]) != pytest.approx(
        factor["linear_rotation_rad"], abs=1e-12
    )
    assert res.see_result.solver_diagnostics["relative_linear_residual"] < 1e-10
    assert res.physical_checks_ok


def test_saturated_regime_plateau_and_ambiguity(system):
    rad = _beam(60.0)
    diag = effective_relaxation_diagnostics(rad, system)
    lower_q2 = next(
        c
        for c in diag["critical_hanle_fields"]
        if c.get("term_key") == "lower" and c.get("K") == 2 and c.get("Q_abs") == 2
    )
    BH = lower_q2["B_H_T"]
    fields = [BH, 5 * BH, 10 * BH, 100 * BH, 1000 * BH, 1.0e5 * BH]
    norms = []
    rotations = []
    for B in fields:
        res = calculate_magnetic_interaction(
            rad, atomic_system=system, magnetic_field_T=[0, 0, B], compute_zeeman=False
        )
        resp = res.hanle_diagnostics["response"]
        norms.append(resp["lower_alignment_K2_norm"])
        rot = resp["lower_alignment_plane_rotation_Q2"]
        rotations.append(rot)
        assert resp["regimes"]["lower_K2_Q2"]["regime"] in {
            "intermediate",
            "saturated",
        }
        assert res.physical_checks_ok
    # Strong-field plateau: 100 BH vs 1000 BH changes much less than near BH.
    assert abs(norms[-1] - norms[-2]) < abs(norms[1] - norms[0])
    assert abs(norms[-1] - norms[-2]) / norms[-1] < 0.02
    assert any(
        "saturated" in w.lower() and "not uniquely" in w.lower() for w in res.warnings
    )
    # The Q=2 coherence amplitude is tiny in saturation; rotation diagnostic
    # is reported unavailable rather than over-interpreting numerical phase.
    assert rotations[-1]["available"] is False
    assert "degenerate at saturation" in rotations[-1]["reason"]
    reg = resp["regimes"]["lower_K2_Q2"]
    assert reg["regime"] == "saturated"
    assert reg["analytic_EQ043_modulus"] < 0.01
    # Regime helper thresholds are explicit conventions.
    assert classify_hanle_regime(0.05 * BH, BH)["regime"] == "weak"
    assert classify_hanle_regime(1.0 * BH, BH)["regime"] == "intermediate"
    assert classify_hanle_regime(20.0 * BH, BH)["regime"] == "saturated"


def test_field_orientation_inclination_azimuth_and_frame_covariance(system):
    # Axisymmetric beam along z: azimuth of tilted B around z is unobservable.
    rad_z = RadiationField.collimated_beam(
        [0, 0, 1], Spectrum.constant_occupation(0.01), dilution=0.01
    )
    B = 1.0e-3
    phi0 = calculate_magnetic_interaction_angles(
        rad_z,
        field_T=B,
        inclination_rad=math.radians(60),
        azimuth_rad=0.0,
        atomic_system=system,
        compute_zeeman=False,
    )
    phi90 = calculate_magnetic_interaction_angles(
        rad_z,
        field_T=B,
        inclination_rad=math.radians(60),
        azimuth_rad=math.pi / 2,
        atomic_system=system,
        compute_zeeman=False,
    )
    assert phi0.hanle_diagnostics["response"][
        "lower_alignment_K2_norm"
    ] == pytest.approx(
        phi90.hanle_diagnostics["response"]["lower_alignment_K2_norm"], rel=1e-8
    )
    # Non-axisymmetric beam along x: changing B azimuth changes B-beam angle.
    rad_x = RadiationField.collimated_beam(
        [1, 0, 0], Spectrum.constant_occupation(0.01), dilution=0.01
    )
    parallel = calculate_magnetic_interaction_angles(
        rad_x,
        field_T=5.0e-5,
        inclination_rad=math.pi / 2,
        azimuth_rad=0.0,
        atomic_system=system,
        compute_zeeman=False,
    )
    perp = calculate_magnetic_interaction_angles(
        rad_x,
        field_T=5.0e-5,
        inclination_rad=math.pi / 2,
        azimuth_rad=math.pi / 2,
        atomic_system=system,
        compute_zeeman=False,
    )
    n_par = parallel.hanle_diagnostics["response"]["lower_alignment_K2_norm"]
    n_perp = perp.hanle_diagnostics["response"]["lower_alignment_K2_norm"]
    assert abs(n_par - n_perp) > 1e-2
    # Global rotation covariance: define the same physical beam/B in a rotated
    # world frame; frame-invariant Hanle response must agree.
    R = Frame.from_euler_zyz("rotated", 0.7, 0.4, -0.2)
    rad_world = _beam(60.0)
    B_world = [0.0, 0.0, 5.0e-5]
    res_world = calculate_magnetic_interaction(
        rad_world, atomic_system=system, magnetic_field_T=B_world, compute_zeeman=False
    )
    rad_rot = rad_world.in_frame(R)
    B_local = R.world_to_local(B_world)
    res_rot = calculate_magnetic_interaction(
        rad_rot,
        atomic_system=system,
        magnetic_field_T=B_local,
        magnetic_field_frame=R,
        compute_zeeman=False,
    )
    rw = res_world.hanle_diagnostics["response"]
    rr = res_rot.hanle_diagnostics["response"]
    assert rr["lower_alignment_K2_norm"] == pytest.approx(
        rw["lower_alignment_K2_norm"], rel=1e-8
    )
    assert rr["lower_alignment_K2_depolarization_ratio"] == pytest.approx(
        rw["lower_alignment_K2_depolarization_ratio"], rel=1e-8
    )
    assert rr["lower_orientation_K1_norm"] == pytest.approx(
        rw["lower_orientation_K1_norm"], rel=1e-7
    )


def test_critical_fields_lifetimes_and_relaxation_bookkeeping(system):
    rad = _beam(60.0)
    pump = radiative_pumping_rate_lower_s_inv(rad, system)
    assert pump["rate_s_inv"] == pytest.approx(
        3.0 * system.transitions[1.0].A_ul_s * 1e-4, rel=1e-12
    )
    lifetimes = level_lifetimes(system)
    assert lifetimes["upper"]["J=1"]["lifetime_s"] == pytest.approx(
        1.0 / 1.0216e7, rel=1e-12
    )
    assert lifetimes["lower"]["A_M1_s-1"] == pytest.approx(1.272e-4, rel=1e-12)
    assert lifetimes["lower"]["metastable_lifetime_s"] == pytest.approx(
        1.0 / 1.272e-4, rel=1e-12
    )
    diag = effective_relaxation_diagnostics(rad, system)
    cfs = diag["critical_hanle_fields"]

    def cf(term, J, K, Q):
        return next(
            c
            for c in cfs
            if c.get("term_key") == term
            and abs(c.get("J", -1) - J) < 1e-9
            and c.get("K") == K
            and c.get("Q_abs") == Q
        )

    l22 = cf("lower", 1.0, 2, 2)
    l21 = cf("lower", 1.0, 2, 1)
    assert l22["B_H_G"] * 1e3 == pytest.approx(0.08712, rel=2e-3)
    assert l21["B_H_G"] == pytest.approx(2.0 * l22["B_H_G"], rel=1e-12)
    u12_22 = cf("upper", 1.0, 2, 2)
    u22_22 = cf("upper", 2.0, 2, 2)
    assert u12_22["B_H_G"] == pytest.approx(0.387, rel=2e-3)
    assert u22_22["B_H_G"] == pytest.approx(u12_22["B_H_G"], rel=1e-12)
    assert cf("upper", 1.0, 2, 1)["B_H_G"] == pytest.approx(
        2.0 * u12_22["B_H_G"], rel=1e-12
    )
    j0 = cf("upper", 0.0, 1, 1)
    assert j0["applicable"] is False and j0["B_H_T"] is None
    assert l22["Gamma_components_s_inv"]["radiative_pumping"] > 0.0
    assert l22["Gamma_components_s_inv"]["metastable_M1"] == pytest.approx(1.272e-4)
    # Critical field formula scales inversely with g and Gamma and linearly with Gamma.
    c1 = critical_hanle_field_T(
        K=2, Q_abs=2, g_J=2.0, effective_relaxation_rate_s_inv=100.0
    )
    c2 = critical_hanle_field_T(
        K=2, Q_abs=2, g_J=4.0, effective_relaxation_rate_s_inv=100.0
    )
    c3 = critical_hanle_field_T(
        K=2, Q_abs=2, g_J=2.0, effective_relaxation_rate_s_inv=200.0
    )
    assert c2["B_H_T"] == pytest.approx(0.5 * c1["B_H_T"], rel=1e-12)
    assert c3["B_H_T"] == pytest.approx(2.0 * c1["B_H_T"], rel=1e-12)
    with pytest.raises(ValidationError):
        critical_hanle_field_T(
            K=2, Q_abs=0, g_J=2.0, effective_relaxation_rate_s_inv=100.0
        )
    with pytest.raises(ValidationError):
        critical_hanle_field_T(
            K=1, Q_abs=2, g_J=2.0, effective_relaxation_rate_s_inv=100.0
        )
    # O20 boundaries recomputed from NIST/CODATA.
    bounds = o20_regime_boundaries(rad, system, doppler_width_km_s=10.0)
    assert bounds["B_II_G"] == pytest.approx(0.5808, rel=2e-3)
    assert bounds["B_III_G"] == pytest.approx(818.0, rel=5e-3)
    assert bounds["B_I_G"] == pytest.approx(0.2e-3, rel=1e-12)
    assert bounds["B_IV_G"] == pytest.approx(3000.0, rel=1e-12)
    with pytest.raises(ValidationError):
        classify_hanle_regime(1.0, 1.0, weak_ratio=2.0, saturated_ratio=1.0)


def test_hanle_helpers_direct_phase_response_and_invalid_inputs(system):
    rad = _beam(60.0)
    res0 = calculate_magnetic_interaction(
        rad, atomic_system=system, magnetic_field_T=[0, 0, 0], compute_zeeman=False
    ).see_result
    # At B=0, response with itself has zero rotation and unit depolarization.
    resp = hanle_alignment_response(res0, res0, field_T=0.0, atomic_system=system)
    assert resp["lower_alignment_K2_depolarization_ratio"] == pytest.approx(1.0)
    assert resp["lower_alignment_plane_rotation_Q2"][
        "half_phase_linear_rotation_rad"
    ] == pytest.approx(0.0, abs=1e-12)
    assert resp["warnings"] == []
    # Invalid magnetic field vectors and settings are rejected explicitly.
    with pytest.raises(ValidationError):
        calculate_magnetic_interaction(
            rad, atomic_system=system, magnetic_field_T=[0, 1], compute_zeeman=False
        )
    with pytest.raises(ValidationError):
        MagneticFieldSpec.from_magnitude_angles(-1.0, 0.0, 0.0)
    with pytest.raises(ValidationError):
        MagneticFieldSpec.from_magnitude_angles(float("nan"), 0.0, 0.0)
    with pytest.raises(ValidationError):
        SEESolverSettings(collision_model="approximate")
