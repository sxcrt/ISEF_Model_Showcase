"""Zeeman-effect, weak/strong-field and polarization geometry tests (magnetic/collision stage)."""

from __future__ import annotations

import math
import numpy as np
import pytest

from atomic_physics_engine.atomic_system import HeIAtomicSystem
from atomic_physics_engine.constants import BOHR_MAGNETON, PLANCK_CONSTANT
from atomic_physics_engine.coordinates import Frame
from atomic_physics_engine.errors import ValidationError, WeakFieldApproximationError
from atomic_physics_engine.units import tesla_to_gauss
from atomic_physics_engine.zeeman import (
    compute_weak_field_zeeman_components,
    compute_zeeman_result,
)


@pytest.fixture(scope="module")
def system():
    return HeIAtomicSystem.load_default()


def _component(components, **criteria):
    out = []
    for c in components:
        ok = True
        for k, v in criteria.items():
            if isinstance(v, float):
                ok = ok and abs(float(c[k]) - v) < 1e-8
            else:
                ok = ok and c[k] == v
        if ok:
            out.append(c)
    return out


def test_zero_field_components_selection_rules_and_sum_rule(system):
    zr = compute_zeeman_result(system, 0.0)
    assert zr.field_T == 0.0 and zr.field_G == 0.0
    assert zr.diagnostics["weak_field_validity"]["valid"] is True
    assert zr.diagnostics["strength_sum_rule"]["max_abs_sum_minus_one"] < 1e-10
    # At B=0 the J=1 -> J=1 q=0 (M=0->0) E1 component is forbidden; 18 nonzero
    # components remain across J_u=0,1,2.
    assert len(zr.components) == 18
    assert all(
        not (
            c["upper_zero_field_J"] == 1.0
            and c["M_upper"] == 0.0
            and c["M_lower"] == 0.0
            and c["q"] == 0
        )
        for c in zr.components
    )
    # Frequencies match the three NIST transitions.
    transition_freqs = [tr.frequency_Hz for tr in system.transitions.values()]
    for c in zr.components:
        assert min(abs(c["frequency_exact_hz"] - f) for f in transition_freqs) < 1.0
        assert c["component_label"] in {"pi", "sigma_plus", "sigma_minus"}
        assert c["line_strength_upper_sublevel_normalized"] > 0.0
    # J=0 upper components from the three lower M sublevels have strength 1/3.
    j0 = [c for c in zr.components if c["upper_zero_field_J"] == 0.0]
    assert len(j0) == 3
    assert sorted(c["q"] for c in j0) == [-1, 0, 1]
    assert all(
        c["line_strength_upper_sublevel_normalized"]
        == pytest.approx(1.0 / 3.0, rel=1e-10)
        for c in j0
    )
    # Total strength per upper field-dressed state = 1.
    totals = {}
    for c in zr.components:
        key = (c["M_upper"], c["upper_branch_index"])
        totals[key] = (
            totals.get(key, 0.0) + c["line_strength_upper_sublevel_normalized"]
        )
    assert len(totals) == 9
    assert all(v == pytest.approx(1.0, abs=1e-10) for v in totals.values())


def test_weak_field_shifts_lande_factors_and_pi_sigma_polarization(system):
    B_G = 0.5
    # Transverse view: k along x, north_hint along z (parallel to B=z) => sky x parallel B.
    zr_t = compute_zeeman_result(
        system,
        B_G * 1e-4,
        line_of_sight_world=[1.0, 0.0, 0.0],
        north_hint_world=[0.0, 0.0, 1.0],
    )
    assert zr_t.diagnostics["weak_field_validity"]["valid"] is True
    assert (
        zr_t.diagnostics["weak_field_validity"]["max_mixing_fraction_non_dominant"]
        < 1e-5
    )
    # Weak-field stretched component (+2 -> +1, q=+1): g_u=1.5,g_l=2
    # Delta nu = (mu_B B/h)(1.5*2 - 2*1) = (mu_B B/h).
    weak_base = BOHR_MAGNETON.value * (B_G * 1e-4) / PLANCK_CONSTANT.value
    stretched = [
        c
        for c in zr_t.components
        if c["upper_zero_field_J"] == 2.0
        and c["M_upper"] == 2.0
        and c["M_lower"] == 1.0
    ]
    assert len(stretched) == 1
    cs = stretched[0]
    assert cs["shift_weak_field_hz"] == pytest.approx(weak_base, rel=1e-12)
    assert cs["shift_exact_from_zero_field_transition_hz"] == pytest.approx(
        weak_base, rel=1e-3
    )
    assert abs(cs["frequency_difference_exact_minus_weak_hz"]) < 1e-2 * abs(weak_base)
    # At finite B, J-mixing activates the previously forbidden J1->J1 q=0 pi line.
    assert len(zr_t.components) == 19
    activated = [
        c
        for c in zr_t.components
        if c["upper_zero_field_J"] == 1.0
        and c["M_upper"] == 0.0
        and c["M_lower"] == 0.0
        and c["q"] == 0
    ]
    assert len(activated) == 1
    assert activated[0]["line_strength_upper_sublevel_normalized"] > 0.0
    assert activated[0]["upper_mixing_fraction_non_dominant"] > 0.0

    # Polarization geometry for the J=0 upper: q=0 pi is linear parallel to B
    # (sky x = B), q=+/-1 sigma is linear perpendicular to B (sky y).
    j0 = [c for c in zr_t.components if c["upper_zero_field_J"] == 0.0]
    pi = next(c for c in j0 if c["q"] == 0)
    sig = [c for c in j0 if c["q"] != 0]
    assert pi["polarization"]["q_over_i"] == pytest.approx(1.0, abs=1e-10)
    assert pi["polarization"]["u_over_i"] == pytest.approx(0.0, abs=1e-10)
    assert pi["polarization"]["linear_polarization_fraction"] == pytest.approx(
        1.0, abs=1e-10
    )
    for c in sig:
        assert c["polarization"]["q_over_i"] == pytest.approx(-1.0, abs=1e-10)
        assert c["polarization"]["circular_polarization_fraction"] == pytest.approx(
            0.0, abs=1e-10
        )

    # Longitudinal view along B=z: pi dipole along k has zero transverse
    # intensity; sigma components are circular with opposite V signs.
    zr_l = compute_zeeman_result(
        system,
        B_G * 1e-4,
        line_of_sight_world=[0.0, 0.0, 1.0],
        north_hint_world=[1.0, 0.0, 0.0],
    )
    j0_l = [c for c in zr_l.components if c["upper_zero_field_J"] == 0.0]
    pi_l = next(c for c in j0_l if c["q"] == 0)
    assert pi_l["polarization"]["I_directional"] < 1e-20
    sl = [c for c in j0_l if c["q"] != 0]
    assert len(sl) == 2
    assert all(
        abs(c["polarization"]["v_over_i"]) == pytest.approx(1.0, abs=1e-8) for c in sl
    )
    assert sl[0]["polarization"]["v_over_i"] * sl[1]["polarization"]["v_over_i"] < 0.0
    assert all(
        abs(c["polarization"]["linear_polarization_fraction"]) < 1e-8 for c in sl
    )
    # q labels are sigma_plus/minus but Stokes V sign not assumed from label.
    assert {c["q"] for c in sl} == {-1, 1}


def test_strong_field_paschen_back_and_weak_field_failure(system):
    B_G = 1000.0
    zr = compute_zeeman_result(system, B_G * 1e-4)
    v = zr.diagnostics["weak_field_validity"]
    assert v["valid"] is False
    assert v["mixing_valid"] is False
    assert v["max_mixing_fraction_non_dominant"] > 0.05
    assert v["fine_structure_paschen_back_boundary_G"] == pytest.approx(818.0, rel=5e-3)
    assert any("NOT valid" in w for w in zr.warnings)
    assert any("Paschen-Back" in w for w in zr.warnings)
    assert zr.diagnostics["strength_sum_rule"]["max_abs_sum_minus_one"] < 1e-9
    # Weak-field-only request must fail outside validity instead of being used.
    with pytest.raises(WeakFieldApproximationError):
        compute_weak_field_zeeman_components(system, B_G * 1e-4, require_valid=True)
    weak_forced = compute_weak_field_zeeman_components(
        system, B_G * 1e-4, require_valid=False
    )
    assert weak_forced["weak_field_valid"] is False
    # In the weak-field regime the explicit helper succeeds.
    weak_ok = compute_weak_field_zeeman_components(system, 5.0e-5, require_valid=True)
    assert weak_ok["weak_field_valid"] is True
    # At high field mixed-J components deviate strongly from weak linear shifts.
    # (The stretched |J=2,M=2> <-> |J=1,M=1> state is unique for M=2 and stays
    # exactly linear; it is not a Paschen-Back mixing test.)
    max_deviation_hz = max(
        abs(c["shift_exact_minus_shift_weak_hz"]) for c in zr.components
    )
    assert max_deviation_hz > 1.0e6
    mixing_comp = max(
        zr.components,
        key=lambda c: abs(c["shift_exact_minus_shift_weak_hz"]),
    )
    assert mixing_comp["upper_mixing_fraction_non_dominant"] > 0.05
    # Exact eigenvalues remain finite and the upper-term J-mixing is explicit.
    terms = zr.diagnostics["field_dressed_terms"]
    max_mix_upper = max(
        st["mixing_fraction_non_dominant"]
        for branch in terms["upper"]["levels_by_M"].values()
        for st in branch
    )
    assert max_mix_upper > 0.05
    # Fine-structure boundary warning around/exceeded at 1000 G.
    assert tesla_to_gauss(zr.field_T) > 800.0


def test_different_lande_factors_and_custom_gs_sensitivity(system):
    # Custom g_L/g_S (e.g. orbital anomaly and spin g) change LS g_J and
    # weak-field shifts while leaving zero-field energies/selection rules unchanged.
    gl = 1.2
    gs = 2.00231930436256
    custom = HeIAtomicSystem(system.model, g_L=gl, g_S=gs)
    assert custom.lande_g("lower", 1.0) == pytest.approx(gs, rel=1e-14)
    assert custom.lande_g("upper", 0.0) == 0.0
    assert custom.lande_g("upper", 1.0) == pytest.approx(0.5 * (gl + gs), rel=1e-14)
    assert custom.lande_g("upper", 2.0) == pytest.approx(0.5 * (gl + gs), rel=1e-14)
    assert custom.summary()["g_L"] == gl
    assert custom.summary()["g_S"] == gs
    assert "custom g_L,g_S" in custom.summary()["lande_g_origin"]
    B_T = 5.0e-5  # 0.5 G
    base = compute_zeeman_result(system, B_T)
    alt = compute_zeeman_result(custom, B_T)
    assert alt.diagnostics["weak_field_validity"]["valid"] is True
    weak_base = BOHR_MAGNETON.value * B_T / PLANCK_CONSTANT.value

    def stretched_shift(z):
        c = [
            x
            for x in z.components
            if x["upper_zero_field_J"] == 2.0
            and x["M_upper"] == 2.0
            and x["M_lower"] == 1.0
        ][0]
        return c["shift_weak_field_hz"]

    expected_custom = weak_base * (0.5 * (gl + gs) * 2.0 - gs * 1.0)
    assert stretched_shift(alt) == pytest.approx(expected_custom, rel=1e-12)
    assert stretched_shift(alt) != pytest.approx(stretched_shift(base), rel=1e-6)
    # Zero-field frequencies unchanged by magnetic g factors.
    b0 = compute_zeeman_result(system, 0.0)
    a0 = compute_zeeman_result(custom, 0.0)
    assert sorted(round(c["frequency_exact_hz"], 3) for c in b0.components) == sorted(
        round(c["frequency_exact_hz"], 3) for c in a0.components
    )
    # Critical field scales inversely with g_J: custom lower g_S -> smaller B_H.
    from atomic_physics_engine.hanle import effective_relaxation_diagnostics
    from atomic_physics_engine.radiation_field import RadiationField, Spectrum

    rad = RadiationField.collimated_beam(
        [math.sin(math.radians(60)), 0, math.cos(math.radians(60))],
        Spectrum.constant_occupation(0.01),
        dilution=0.01,
    )

    def lower_BH(sys):
        d = effective_relaxation_diagnostics(rad, sys, include_metastable_m1=False)
        return next(
            c["B_H_T"]
            for c in d["critical_hanle_fields"]
            if c.get("term_key") == "lower" and c.get("K") == 2 and c.get("Q_abs") == 2
        )

    assert lower_BH(custom) == pytest.approx(lower_BH(system) * 2.0 / gs, rel=1e-12)
    # An orbital anomaly alone also changes upper g and critical fields.
    custom2 = HeIAtomicSystem(system.model, g_L=1.1, g_S=2.0)
    assert lower_BH(custom2) == pytest.approx(lower_BH(system), rel=1e-12)
    d2 = effective_relaxation_diagnostics(rad, custom2, include_metastable_m1=False)
    upper_BH_custom2 = next(
        c["B_H_T"]
        for c in d2["critical_hanle_fields"]
        if c.get("term_key") == "upper"
        and c.get("J") == 1.0
        and c.get("K") == 2
        and c.get("Q_abs") == 2
    )
    d0 = effective_relaxation_diagnostics(rad, system, include_metastable_m1=False)
    upper_BH_base = next(
        c["B_H_T"]
        for c in d0["critical_hanle_fields"]
        if c.get("term_key") == "upper"
        and c.get("J") == 1.0
        and c.get("K") == 2
        and c.get("Q_abs") == 2
    )
    assert upper_BH_custom2 == pytest.approx(
        upper_BH_base * 1.5 / (0.5 * (1.1 + 2.0)), rel=1e-12
    )


def test_zeeman_orientation_projection_and_invalid_inputs(system):
    B_T = 5.0e-5
    # For B along z and transverse observer k=x, sky x=north=z, we got pi Q/I=+1.
    # Rotate observer sky basis by 90 degrees around k (north=y): pi and sigma
    # linear Stokes Q should flip sign while line strengths/frequencies stay
    # identical and the polarization remains linear.
    z1 = compute_zeeman_result(
        system,
        B_T,
        line_of_sight_world=[1.0, 0.0, 0.0],
        north_hint_world=[0.0, 0.0, 1.0],
    )
    z2 = compute_zeeman_result(
        system,
        B_T,
        line_of_sight_world=[1.0, 0.0, 0.0],
        north_hint_world=[0.0, 1.0, 0.0],
    )
    j0_1 = [c for c in z1.components if c["upper_zero_field_J"] == 0.0 and c["q"] == 0][
        0
    ]
    j0_2 = [c for c in z2.components if c["upper_zero_field_J"] == 0.0 and c["q"] == 0][
        0
    ]
    assert j0_2["polarization"]["q_over_i"] == pytest.approx(
        -j0_1["polarization"]["q_over_i"], abs=1e-10
    )
    assert j0_1["polarization"]["linear_polarization_fraction"] == pytest.approx(
        1.0, abs=1e-10
    )
    # Energies/line strengths are independent of observation direction.
    assert len(z1.components) == len(z2.components)
    for a, b in zip(z1.components, z2.components):
        assert a["frequency_exact_hz"] == pytest.approx(
            b["frequency_exact_hz"], rel=1e-14
        )
        assert a["line_strength_upper_sublevel_normalized"] == pytest.approx(
            b["line_strength_upper_sublevel_normalized"], rel=1e-12
        )
    # Magnetic field along x with observer along z (transverse to B): B-frame
    # rotation changes dipole projections but not field-dressed frequencies.
    mag_x = Frame.from_z_axis("mag_x", [1.0, 0.0, 0.0], x_hint=[0.0, 0.0, 1.0])
    zx = compute_zeeman_result(
        system,
        B_T,
        magnetic_frame=mag_x,
        line_of_sight_world=[0.0, 0.0, 1.0],
        north_hint_world=[0.0, 1.0, 0.0],
    )
    zz = compute_zeeman_result(
        system,
        B_T,
        magnetic_frame=Frame.world(),
        line_of_sight_world=[0.0, 0.0, 1.0],
        north_hint_world=[0.0, 1.0, 0.0],
    )
    assert sorted(round(c["frequency_exact_hz"], 2) for c in zx.components) == sorted(
        round(c["frequency_exact_hz"], 2) for c in zz.components
    )
    # Observer along B for zz makes pi vanish; for zx B is transverse so pi
    # has nonzero directional intensity. Orientation matters for polarization.
    pi_zz = [
        c for c in zz.components if c["upper_zero_field_J"] == 0.0 and c["q"] == 0
    ][0]
    pi_zx = [
        c for c in zx.components if c["upper_zero_field_J"] == 0.0 and c["q"] == 0
    ][0]
    assert pi_zz["polarization"]["I_directional"] < 1e-20
    assert pi_zx["polarization"]["I_directional"] > 1e-3
    # Input validation.
    with pytest.raises(ValidationError):
        compute_zeeman_result(system, -1.0e-4)
    with pytest.raises(ValidationError):
        compute_zeeman_result(
            system,
            1e-4,
            observer_frame_object=Frame.world(),
            line_of_sight_world=[0, 0, 1],
        )
    with pytest.raises(ValidationError):
        compute_zeeman_result(system, 1e-4, weak_field_mixing_tolerance=0.0)
