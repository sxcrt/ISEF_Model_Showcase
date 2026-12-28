"""Physical and numerical tests for the radiation/SEE stage statistical-equilibrium engine."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from atomic_physics_engine.atomic_alignment import (
    alignment_component_table,
    compare_lower_populations_to_o20,
    compute_atomic_alignment,
    hanle_critical_field_G,
    hanle_critical_field_T,
    hanle_steady_state_factor,
    larmor_omega_rad_s,
    o20_lower_populations,
    radiation_anisotropy_summary,
)
from atomic_physics_engine.atomic_system import HeIAtomicSystem
from atomic_physics_engine.constants import (
    BOHR_MAGNETON,
    BOLTZMANN_CONSTANT,
    PLANCK_CONSTANT,
    REDUCED_PLANCK_CONSTANT,
)
from atomic_physics_engine.coordinates import Frame
from atomic_physics_engine.density_matrix import (
    density_tensors_same_level,
    hermiticity_error,
    min_eigenvalue_hermitian,
    tensors_to_block,
)
from atomic_physics_engine.errors import (
    IllConditionedSystemError,
    SingularSteadyStateError,
    StatisticalEquilibriumError,
    ValidationError,
)
from atomic_physics_engine.radiation_field import (
    LimbDarkening,
    RadiationField,
    Spectrum,
)
from atomic_physics_engine.statistical_equilibrium import (
    SEESolverSettings,
    solve_statistical_equilibrium,
    weighted_transition_frequency,
)

FREQ = 2.767e14


@pytest.fixture(scope="module")
def system(built_model):
    return HeIAtomicSystem.from_he_i_model(built_model)


def _beam(direction, nbar=1.0e-4, dilution=0.01):
    # Beam occupation nbar/dilution; integrated field occupation is nbar.
    spec = Spectrum.constant_occupation(nbar / dilution)
    return RadiationField.collimated_beam(direction, spec, dilution=dilution)


def test_atomic_system_structure_hamiltonian_and_dipole_normalization(system):
    assert system.n_lower == 3
    assert system.n_upper == 9
    assert sorted(system.transitions) == [0.0, 1.0, 2.0]
    for J in (0.0, 1.0, 2.0):
        tr = system.transitions[J]
        assert tr.A_ul_s == pytest.approx(1.0216e7)
        assert tr.lower_J == 1.0
        assert tr.upper_J == J
        blocks = system.dipole_cartesian_block(J)
        assert [b.shape for b in blocks] == [(int(2 * J + 1), 3)] * 3
        total_norms = sum(np.sum(np.abs(D) ** 2, axis=1).real for D in blocks)
        assert np.allclose(total_norms, 1.0, atol=1e-10)
    # Exact weak-field magnetic slopes match LS g_J M.
    check = system.g_factor_consistency_check(1e-4)
    for term_key in ("lower", "upper"):
        assert max(abs(row["difference"]) for row in check[term_key]) < 1e-10
    # Zero-field Hamiltonian is diagonal in J with NIST fine-structure splittings.
    H_l, H_u = system.hamiltonian_blocks(0.0)
    assert np.max(np.abs(H_l - H_l.conj().T)) < 1e-20
    assert np.max(np.abs(H_u - H_u.conj().T)) < 1e-20
    # High-field limit remains finite and continuous across B_III (~818 G = 0.0818 T).
    for B in (0.0, 0.01, 0.0818, 1.0):
        ev = system.field_dressed_eigenvalues("upper", B)
        assert len(ev) == 5  # M=-2..2
        for item in ev:
            assert all(math.isfinite(v) for v in item["eigenvalues_cm"])
    summary = system.summary()
    assert summary["model_id"] == "he_i_10830_m2a_nist"
    assert summary["collision_model"] == "none"
    assert len(summary["missing_parameter_names"]) >= 13


def test_isotropic_unpolarized_radiation_gives_zero_alignment(system):
    spec = Spectrum.constant_occupation(1.0e-4)
    iso = RadiationField.uniform_isotropic(spec)
    res = compute_atomic_alignment(iso, atomic_system=system)
    assert res.physical_checks_ok
    assert res.trace_total == pytest.approx(1.0, abs=1e-12)
    assert res.trace_lower + res.trace_upper == pytest.approx(1.0, abs=1e-12)
    assert min_eigenvalue_hermitian(res.rho_lower) >= -1e-12
    assert min_eigenvalue_hermitian(res.rho_upper) >= -1e-12
    assert hermiticity_error(res.rho_lower) < 1e-13
    assert hermiticity_error(res.rho_upper) < 1e-13
    # Equal M-sublevel populations and all K>0 tensors zero.
    pops = res.populations["lower_sublevel_populations_normalized_to_lower_trace"]
    assert all(v == pytest.approx(1.0 / 3.0, abs=1e-12) for v in pops.values())
    for (term, J1, J2, K, Q), val in res.tensors.items():
        if K > 0:
            assert abs(val) < 1e-12
    assert res.alignment["lower_alignment_K2_norm"] < 1e-12
    assert res.alignment["lower_orientation_K1_norm"] < 1e-12
    assert res.alignment["upper_alignment_K2_K3_K4_norm"] < 1e-12
    # Equal population per magnetic sublevel across upper J in isotropic flat mode.
    per_sub = [
        res.populations["upper_level_populations"][f"J={int(J)}"] / (2 * J + 1)
        for J in (0.0, 1.0, 2.0)
    ]
    assert max(per_sub) - min(per_sub) < 1e-15
    # Isotropic unpolarized radiation with a static B along z adds no alignment.
    res_b = compute_atomic_alignment(
        iso, atomic_system=system, magnetic_field_T=[0.0, 0.0, 1.0e-4]
    )
    assert res_b.alignment["lower_alignment_K2_norm"] < 1e-12
    assert res_b.alignment["lower_orientation_K1_norm"] < 1e-12


def test_anisotropic_illumination_alignment_signs_directions_and_symmetries(system):
    nbar = 1.0e-4
    # Beam along z: |M|=1 overpopulated relative to M=0 => rho^2_0 > 0.
    res_z = compute_atomic_alignment(
        _beam([0, 0, 1], nbar), atomic_system=system, magnetic_field_T=[0, 0, 0]
    )
    p = res_z.lower_normalized_populations()
    assert p["M=-1"] == pytest.approx(p["M=+1"], abs=1e-14)
    assert p["M=-1"] > p["M=+0"]
    assert res_z.tensor("lower", 1, 1, 2, 0).real > 0.0
    assert abs(res_z.tensor("lower", 1, 1, 2, 2)) < 1e-12
    assert res_z.alignment["lower_orientation_K1_norm"] < 1e-12  # unpolarized, B=0
    # Opposite beam direction is identical for this unpolarized scalar field.
    res_mz = compute_atomic_alignment(
        _beam([0, 0, -1], nbar), atomic_system=system, magnetic_field_T=[0, 0, 0]
    )
    assert np.max(np.abs(res_z.rho_lower - res_mz.rho_lower)) < 1e-13
    assert np.max(np.abs(res_z.rho_upper - res_mz.rho_upper)) < 1e-13
    # Beam perpendicular to the quantization axis: M=0 overpopulated => rho^2_0 < 0.
    res_x = compute_atomic_alignment(
        _beam([1, 0, 0], nbar), atomic_system=system, magnetic_field_T=[0, 0, 0]
    )
    px = res_x.lower_normalized_populations()
    assert px["M=+0"] > px["M=+1"]
    assert res_x.tensor("lower", 1, 1, 2, 0).real < 0.0
    # Quantum coherences encode the alignment axis when it is not the z axis.
    assert abs(res_x.tensor("lower", 1, 1, 2, 2)) > 1e-4
    # Different illumination directions give different physical alignment tensors.
    assert np.max(np.abs(res_z.rho_lower - res_x.rho_lower)) > 1e-3
    # Beam tilted in the x-z plane produces both diagonal and Q=+/-2 coherences.
    th = math.radians(60.0)
    res_t = compute_atomic_alignment(
        _beam([math.sin(th), 0.0, math.cos(th)], nbar),
        atomic_system=system,
        magnetic_field_T=[0, 0, 0],
    )
    assert abs(res_t.tensor("lower", 1, 1, 2, 0)) > 1e-4
    assert abs(res_t.tensor("lower", 1, 1, 2, 2)) > 1e-4
    assert all(res_t.solver_diagnostics[k] for k in ("physical_checks_ok",))
    # Higher radiation occupation asymptotically scales upper population linearly at low nbar.
    res2 = compute_atomic_alignment(
        _beam([0, 0, 1], 2.0e-4), atomic_system=system, magnetic_field_T=[0, 0, 0]
    )
    assert res2.trace_upper / res_z.trace_upper == pytest.approx(2.0, rel=2e-2)


def test_zero_radiation_input_is_singular_not_silently_padded(system):
    zero_spec = Spectrum.constant_occupation(0.0)
    zero_field = RadiationField.collimated_beam([0, 0, 1], zero_spec, dilution=0.1)
    rt = zero_field.tensors_at(FREQ)
    assert all(v == 0.0 for v in rt.J.values())
    with pytest.raises(SingularSteadyStateError) as excinfo:
        solve_statistical_equilibrium(
            zero_field, atomic_system=system, magnetic_field_T=[0, 0, 0]
        )
    details = excinfo.value.details
    assert "diagnostics" in details
    diag = details["diagnostics"]
    assert diag["failure_reason"] == "singular_or_non_unique"
    assert diag["nullity_estimate"] > 0
    assert (
        "zero radiation" in str(excinfo.value).lower()
        or "non-unique" in str(excinfo.value).lower()
    )
    # Isotropic zero radiation is equally non-unique (no pumping/sink for lower M).
    with pytest.raises(SingularSteadyStateError):
        solve_statistical_equilibrium(
            RadiationField.uniform_isotropic(zero_spec), atomic_system=system
        )


def test_solver_diagnostics_conditioning_and_physical_checks(system):
    rad = _beam([math.sin(0.6), 0.0, math.cos(0.6)], 1.0e-4)
    res = solve_statistical_equilibrium(
        rad, atomic_system=system, magnetic_field_T=[2e-4, 0.0, 5e-4]
    )
    d = res.solver_diagnostics
    assert res.physical_checks_ok is True
    assert res.trace_total == pytest.approx(1.0, abs=1e-11)
    assert d["trace_error"] < 1e-11
    assert d["relative_linear_residual"] < 1e-12
    assert d["residual_scaled_inf"] < 1e-12
    assert d["hermiticity_error_lower"] < 1e-12
    assert d["hermiticity_error_upper"] < 1e-12
    assert d["tensor_hermiticity_error"] < 1e-12
    assert d["min_eigenvalue_global"] >= -1e-12
    assert d["positivity_ok"] is True
    assert d["rank_estimate"] == d["linear_system_dimension"]
    assert d["nullity_estimate"] == 0
    assert isinstance(d["condition_number"], float)
    assert 1.0 < d["condition_number"] < 1e12
    assert d["method"].startswith("direct dense LU")
    assert len(d["physical_check_failures"]) == 0
    # An artificially tiny condition-number limit must fail loudly with diagnostics.
    with pytest.raises(IllConditionedSystemError) as excinfo:
        solve_statistical_equilibrium(
            rad,
            atomic_system=system,
            magnetic_field_T=[0, 0, 0],
            settings=SEESolverSettings(condition_number_limit=1.0),
        )
    assert excinfo.value.details["diagnostics"]["failure_reason"] == "ill_conditioned"
    assert excinfo.value.details["diagnostics"]["condition_number"] > 1.0
    # Invalid settings are rejected explicitly.
    with pytest.raises(ValidationError):
        SEESolverSettings(collision_model="approximate")
    with pytest.raises(ValidationError):
        SEESolverSettings(radiation_coupling_mode="unknown")
    with pytest.raises(ValidationError):
        SEESolverSettings(method="svd")
    with pytest.raises(ValidationError):
        solve_statistical_equilibrium(
            rad, atomic_system=system, magnetic_field_T=[0, 0]
        )


def test_density_tensor_representation_roundtrip_from_solver(system):
    rad = _beam([0.2, 0.3, 0.9], 1.0e-4)
    res = solve_statistical_equilibrium(
        rad, atomic_system=system, magnetic_field_T=[0, 0, 1.0e-3]
    )
    # Lower block roundtrip from stored irreducible tensors.
    lower_t = res.tensor_dict_for("lower", 1.0, 1.0)
    lower_M = [st.M for st in system.states_for("lower", 1.0)]
    rho_l_rec = tensors_to_block(lower_t, 1.0, 1.0, lower_M, lower_M)
    assert np.max(np.abs(rho_l_rec - res.rho_lower)) < 1e-12
    # Upper ordered pairs: all allowed ranks K=|J-J'|..J+J' are present.
    for J1 in (0.0, 1.0, 2.0):
        for J2 in (0.0, 1.0, 2.0):
            M1 = [st.M for st in system.states_for("upper", J1)]
            M2 = [st.M for st in system.states_for("upper", J2)]
            rows = system.indices_for_level("upper", J1)
            cols = system.indices_for_level("upper", J2)
            block = res.rho_upper[np.ix_(rows, cols)]
            tblock = res.tensor_dict_for("upper", J1, J2)
            expected_ranks = set(range(int(abs(J1 - J2)), int(J1 + J2) + 1))
            assert {K for K, _ in tblock} == expected_ranks
            rec = tensors_to_block(tblock, J1, J2, M1, M2)
            assert np.max(np.abs(rec - block)) < 1e-12
    # Upper J=2 diagonal supports K=0..4 including hexadecapole.
    t22 = res.tensor_dict_for("upper", 2.0, 2.0)
    assert {K for K, Q in t22} == {0, 1, 2, 3, 4}
    # EQ-005 tensor Hermiticity and trace relation.
    for J1, J2 in [(0.0, 1.0), (1.0, 2.0), (0.0, 2.0)]:
        for K in range(int(abs(J1 - J2)), int(J1 + J2) + 1):
            for Q in range(-K, K + 1):
                lhs = res.tensor("upper", J1, J2, K, Q)
                rhs = (-1.0 if int(round(J1 - J2 - Q)) % 2 else 1.0) * np.conj(
                    res.tensor("upper", J2, J1, K, -Q)
                )
                assert lhs == pytest.approx(rhs, abs=1e-11)
    assert res.tensor("lower", 1.0, 1.0, 0, 0).real == pytest.approx(
        res.trace_lower / math.sqrt(3.0), abs=1e-12
    )
    # Component table helper filters/exports consistently.
    table = alignment_component_table(res, min_abs=1e-3)
    assert all(row["abs"] >= 1e-3 for row in table)
    assert any(row["term"] == "lower" and row["K"] == 2 for row in table)


def test_detailed_balance_with_blackbody_per_transition_and_flat(system):
    T = 1500.0
    iso = RadiationField.uniform_isotropic(Spectrum.blackbody(T))
    res = solve_statistical_equilibrium(
        iso,
        atomic_system=system,
        settings=SEESolverSettings(radiation_coupling_mode="per_transition"),
    )
    assert res.trace_total == pytest.approx(1.0, abs=1e-12)
    rho_l_per = res.trace_lower / 3.0
    for J in (0.0, 1.0, 2.0):
        tr = system.transitions[J]
        expected = math.exp(
            -PLANCK_CONSTANT.value * tr.frequency_Hz / (BOLTZMANN_CONSTANT.value * T)
        )
        up_per = res.populations["upper_level_populations"][f"J={int(J)}"] / (2 * J + 1)
        assert up_per / rho_l_per == pytest.approx(expected, rel=1e-10)
    # Flat-mode common reference frequency: equal per-sublevel ratio governed by reference nbar.
    res_flat = solve_statistical_equilibrium(
        iso,
        atomic_system=system,
        settings=SEESolverSettings(radiation_coupling_mode="flat_multiplet"),
    )
    nu_ref = weighted_transition_frequency(system)
    nbar_ref = float(Spectrum.blackbody(T).occupation_at(nu_ref))
    rho_l_flat = res_flat.trace_lower / 3.0
    ratios = [
        res_flat.populations["upper_level_populations"][f"J={int(J)}"]
        / (2 * J + 1)
        / rho_l_flat
        for J in (0.0, 1.0, 2.0)
    ]
    assert max(ratios) - min(ratios) < 1e-12
    assert ratios[0] == pytest.approx(nbar_ref / (1.0 + nbar_ref), rel=1e-10)
    # Disabling stimulated emission changes the balance and is recorded.
    res_nostim = solve_statistical_equilibrium(
        iso,
        atomic_system=system,
        settings=SEESolverSettings(
            radiation_coupling_mode="per_transition",
            include_stimulated_emission=False,
        ),
    )
    x1 = (
        PLANCK_CONSTANT.value
        * system.transitions[1.0].frequency_Hz
        / (BOLTZMANN_CONSTANT.value * T)
    )
    expected_no_stim = 1.0 / math.expm1(x1)
    ratio_nostim = (
        res_nostim.populations["upper_level_populations"]["J=1"]
        / 3.0
        / (res_nostim.trace_lower / 3.0)
    )
    assert ratio_nostim == pytest.approx(expected_no_stim, rel=1e-8)
    assert res_nostim.trace_upper > res.trace_upper  # missing stimulated downward rate
    assert res_nostim.radiation_summary["include_stimulated_emission"] is False


def test_o20_analytic_lower_populations_and_magic_angle_limit(system):
    nbar = 1.0e-4
    B_T = 0.5e-4  # 0.5 G: fast-precession lower regime, small upper Hanle/J-mixing residual
    max_err = 0.0
    for theta_deg in (0.0, 30.0, 90.0, 180.0):
        th = math.radians(theta_deg)
        n = [math.sin(th), 0.0, math.cos(th)]
        res = solve_statistical_equilibrium(
            _beam(n, nbar), atomic_system=system, magnetic_field_T=[0, 0, B_T]
        )
        comp = compare_lower_populations_to_o20(res, th)
        max_err = max(max_err, comp["max_abs_difference"])
        analytic = o20_lower_populations(th)
        assert analytic["trace"] == pytest.approx(1.0, abs=1e-12)
        assert comp["max_abs_difference"] < 1.0e-4
    assert max_err < 1.0e-4
    # Magic angle: cos(2 theta) = -1/3 => equal populations 1/3.
    theta_magic = math.acos(1.0 / math.sqrt(3.0))
    analytic_magic = o20_lower_populations(theta_magic)
    assert analytic_magic["M=+1"] == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert analytic_magic["M=0"] == pytest.approx(1.0 / 3.0, abs=1e-12)
    n = [math.sin(theta_magic), 0.0, math.cos(theta_magic)]
    res_magic = solve_statistical_equilibrium(
        _beam(n, nbar), atomic_system=system, magnetic_field_T=[0, 0, B_T]
    )
    pops = res_magic.lower_normalized_populations()
    for key in ("M=-1", "M=+0", "M=+1"):
        assert pops[key] == pytest.approx(1.0 / 3.0, abs=1e-5)
    comp_magic = compare_lower_populations_to_o20(res_magic, theta_magic)
    assert comp_magic["max_abs_difference"] < 1e-5
    # Symmetry: theta and pi-theta give the same quadrupole orientation (cos2 same).
    res0 = solve_statistical_equilibrium(
        _beam([0, 0, 1], nbar), atomic_system=system, magnetic_field_T=[0, 0, B_T]
    )
    respi = solve_statistical_equilibrium(
        _beam([0, 0, -1], nbar), atomic_system=system, magnetic_field_T=[0, 0, B_T]
    )
    assert np.max(np.abs(res0.rho_lower - respi.rho_lower)) < 1e-12


def test_coordinate_rotation_solver_equivalence(system):
    nbar = 1.0e-4
    n = np.array([0.3, -0.4, 0.8660254037844386])
    n = n / np.linalg.norm(n)
    B_world = np.array([3.0e-4, -2.0e-4, 5.0e-4])
    rad_world = _beam(n, nbar)
    res_world = solve_statistical_equilibrium(
        rad_world, atomic_system=system, magnetic_field_T=B_world
    )
    mag_frame = Frame.from_z_axis("magnetic", B_world, x_hint=[1.0, 0.0, 0.0])
    rad_mag = rad_world.in_frame(mag_frame)
    Bmag = float(np.linalg.norm(B_world))
    res_mag = solve_statistical_equilibrium(
        rad_mag,
        atomic_system=system,
        magnetic_field_T=[0.0, 0.0, Bmag],
        magnetic_field_frame=mag_frame,
    )
    assert np.max(np.abs(res_world.rho_lower - res_mag.rho_lower)) < 1e-12
    assert np.max(np.abs(res_world.rho_upper - res_mag.rho_upper)) < 1e-12
    for key in res_world.tensors:
        assert res_world.tensors[key] == pytest.approx(res_mag.tensors[key], abs=1e-12)
    # Radiation tensor rotation consistency: direct target frame = Wigner D path.
    rt_world = rad_world.tensors_at(FREQ)
    rt_mag = rad_mag.tensors_at(FREQ)
    R = rad_world.frame.rotation_to(mag_frame)  # world -> magnetic
    # Direct beam tensor in magnetic frame has anisotropy P2(n_mag . z_mag).
    n_mag = R @ n
    assert rt_mag.anisotropy_ratio == pytest.approx(
        (3.0 * n_mag[2] ** 2 - 1.0) / 2.0, abs=1e-12
    )
    assert np.max(
        np.abs(rt_mag.C_cartesian - R @ rt_world.C_cartesian @ R.T)
    ) < 1e-11 * np.max(np.abs(rt_mag.C_cartesian))
    assert res_world.radiation_summary["magnetic_field_magnitude_G"] == pytest.approx(
        np.linalg.norm(B_world) * 1e4
    )


def test_orientation_and_upper_j_jp_coherences_are_retained(system):
    nbar = 1.0e-4
    # At B=0 unpolarized radiation has no handedness: odd-rank orientation vanishes.
    res0 = solve_statistical_equilibrium(
        _beam([0.25, 0.1, 0.96], nbar), atomic_system=system, magnetic_field_T=[0, 0, 0]
    )
    assert res0.alignment["lower_orientation_K1_norm"] < 1e-12
    # With a magnetic field, the axial symmetry breaking populates orientation and
    # upper J-J' coherences while maintaining a valid positive density matrix.
    resB = solve_statistical_equilibrium(
        _beam([0.25, 0.1, 0.96], nbar),
        atomic_system=system,
        magnetic_field_T=[0, 0, 1.0e-3],  # 10 G
    )
    assert resB.physical_checks_ok
    assert resB.alignment["lower_orientation_K1_norm"] > 1e-6
    upper_offdiag = [
        abs(resB.tensor("upper", J1, J2, K, Q))
        for J1 in (0.0, 1.0, 2.0)
        for J2 in (0.0, 1.0, 2.0)
        if J1 != J2
        for K in range(int(abs(J1 - J2)), int(J1 + J2) + 1)
        for Q in range(-K, K + 1)
    ]
    assert max(upper_offdiag) > 1e-8
    # Orientation is explicitly represented as K=1 components, not dropped.
    lower_t = resB.tensor_dict_for("lower", 1.0, 1.0)
    assert any(K == 1 and abs(lower_t[(K, Q)]) > 1e-8 for K, Q in lower_t)


def test_coupling_modes_consistency_and_frequency_manifest(system):
    nbar = 1.0e-4
    rad = _beam([0.2, 0.1, 0.97], nbar)
    settings_flat = SEESolverSettings(radiation_coupling_mode="flat_multiplet")
    settings_pt = SEESolverSettings(radiation_coupling_mode="per_transition")
    res_flat = solve_statistical_equilibrium(
        rad, atomic_system=system, magnetic_field_T=[0, 0, 1e-5], settings=settings_flat
    )
    res_pt = solve_statistical_equilibrium(
        rad, atomic_system=system, magnetic_field_T=[0, 0, 1e-5], settings=settings_pt
    )
    # Constant occupation across the multiplet: modes agree closely; differences
    # quantify the cross-J coherence/spontaneous-recycling approximation.
    pf = res_flat.lower_normalized_populations()
    pp = res_pt.lower_normalized_populations()
    assert max(abs(pf[k] - pp[k]) for k in pf) < 1e-4
    summary_flat = res_flat.radiation_summary
    summary_pt = res_pt.radiation_summary
    assert summary_flat["coupling"]["mode"] == "flat_multiplet"
    assert summary_flat["coupling"]["radiative_J_Jp_coherences_retained"] is True
    assert summary_flat["coupling"]["spontaneous_cross_J_recycling"] is True
    assert summary_pt["coupling"]["mode"] == "per_transition"
    assert summary_pt["coupling"]["radiative_J_Jp_coherences_retained"] is False
    # Flat reference is the g_u-weighted mean of the three transition frequencies.
    nu_ref = weighted_transition_frequency(system)
    assert nu_ref == pytest.approx(
        (
            1 * system.transitions[0.0].frequency_Hz
            + 3 * system.transitions[1.0].frequency_Hz
            + 5 * system.transitions[2.0].frequency_Hz
        )
        / 9.0,
        rel=1e-14,
    )
    assert summary_flat["reference_frequency_hz"] == pytest.approx(nu_ref, rel=1e-14)
    rt_ref = summary_flat["radiation_tensors_at_reference"]
    assert rt_ref["nbar"] == pytest.approx(nbar, rel=1e-12)
    # Per-transition manifest records tensors at each transition frequency.
    rt_trans = summary_pt["radiation_tensors_at_transition_frequencies"]
    assert set(rt_trans) == {"transition_J0", "transition_J1", "transition_J2"}
    for J, key in [
        (0.0, "transition_J0"),
        (1.0, "transition_J1"),
        (2.0, "transition_J2"),
    ]:
        nu = system.transitions[J].frequency_Hz
        expected = rad.tensors_at(nu).to_dict()
        assert rt_trans[key]["nbar"] == pytest.approx(expected["nbar"], rel=1e-12)
        assert rt_trans[key]["anisotropy_ratio_J20_over_J00"] == pytest.approx(
            expected["anisotropy_ratio_J20_over_J00"], rel=1e-12
        )
    # Per-transition mode actually uses frequency-dependent tensors: tabulated
    # intensity variation across the multiplet changes upper-J pumping.
    freqs = np.array(
        [
            system.transitions[0.0].frequency_Hz,
            system.transitions[1.0].frequency_Hz,
            system.transitions[2.0].frequency_Hz,
        ]
    )
    order = np.argsort(freqs)
    spec_var = Spectrum.from_intensity(
        freqs[order], np.array([1.0e-11, 2.0e-11, 4.0e-11])
    )
    field_var = RadiationField.collimated_beam([0, 0, 1], spec_var, dilution=0.1)
    res_var_pt = solve_statistical_equilibrium(
        field_var,
        atomic_system=system,
        settings=SEESolverSettings(radiation_coupling_mode="per_transition"),
    )
    res_var_flat = solve_statistical_equilibrium(
        field_var,
        atomic_system=system,
        settings=SEESolverSettings(radiation_coupling_mode="flat_multiplet"),
    )
    assert res_var_pt.trace_upper > 0.0
    assert res_var_pt.trace_upper != pytest.approx(res_var_flat.trace_upper, rel=1e-5)
    assert res_var_pt.radiation_summary["coupling"]["mode"] == "per_transition"


def test_hanle_analytic_helpers_and_anisotropy_summary(system):
    # EQ-040: 1 G = 1e-4 T => omega_L = 8.7941e6 rad/s.
    assert larmor_omega_rad_s(1.0e-4) == pytest.approx(
        BOHR_MAGNETON.value / REDUCED_PLANCK_CONSTANT.value * 1e-4, rel=1e-15
    )
    assert larmor_omega_rad_s(1.0e-4) == pytest.approx(8.7941000419e6, rel=1e-9)
    # Critical fields EQ-045: lower 2^3S1 Q=2 at nbar=1e-4, Gamma=3 A nbar.
    A = system.transitions[0.0].A_ul_s
    gamma_l = 3.0 * A * 1.0e-4
    B_l_mG = hanle_critical_field_G(2, 2, 2.0, gamma_l) * 1e3
    assert B_l_mG == pytest.approx(0.08712, rel=2e-3)
    B_l_q1_mG = hanle_critical_field_G(2, 1, 2.0, gamma_l) * 1e3
    assert B_l_q1_mG == pytest.approx(2.0 * B_l_mG, rel=1e-12)
    # Upper 2^3P_J (J=1,2, g=1.5), Gamma=A.
    B_u_G = hanle_critical_field_G(2, 2, 1.5, A)
    assert B_u_G == pytest.approx(0.387, rel=2e-3)
    B_u_q1 = hanle_critical_field_G(2, 1, 1.5, A)
    assert B_u_q1 == pytest.approx(2.0 * B_u_G, rel=1e-12)
    # EQ-043 factor at B=0 is 1, at B=B_H(Q) has magnitude 1/sqrt(2), real=imag=1/2.
    assert hanle_steady_state_factor(2, 2, 2.0, gamma_l, 0.0) == pytest.approx(1.0)
    B_T = hanle_critical_field_T(2, 2, 2.0, gamma_l)
    H = hanle_steady_state_factor(2, 2, 2.0, gamma_l, B_T)
    assert abs(H) == pytest.approx(1.0 / math.sqrt(2.0), rel=1e-12)
    assert H.real == pytest.approx(0.5, rel=1e-12)
    assert H.imag == pytest.approx(-0.5, rel=1e-12)
    # |H|<=1 and decreases with |B|; opposite Q conjugates phase.
    assert abs(hanle_steady_state_factor(2, 2, 2.0, gamma_l, 100 * B_T)) < 0.01
    assert hanle_steady_state_factor(2, -2, 2.0, gamma_l, B_T) == pytest.approx(
        np.conj(H), rel=1e-12
    )
    with pytest.raises(ValidationError):
        hanle_critical_field_T(2, 0, 2.0, gamma_l)
    with pytest.raises(ValidationError):
        hanle_steady_state_factor(1, 2, 2.0, gamma_l, 0.0)
    # Radiation anisotropy summary helper.
    rad = _beam([0, 0, 1], 1e-4)
    summary = radiation_anisotropy_summary(rad.tensors_at(FREQ))
    assert summary["J20_over_J00"] == pytest.approx(1.0, abs=1e-12)
    assert summary["is_axisymmetric_about_frame_z"] is True
    assert summary["nbar"] == pytest.approx(1e-4, rel=1e-12)


def test_result_manifest_missing_parameters_and_json_serialization(system, tmp_path):
    rad = _beam([0.1, 0.2, 0.97], 1e-4)
    res = compute_atomic_alignment(
        rad, atomic_system=system, magnetic_field_T=[0, 0, 1e-4]
    )
    manifest = res.missing_parameters
    assert manifest["collision_model"] == "none"
    names = set(manifest["missing_parameter_names"])
    assert "AT_measured_lande_g_HeI_2S3_2P3" in names
    assert "COL_He2S3_H_spin_exchange_rate" in names
    assert "COL_photoionization_He2S3_2P3_cross_section_table" in names
    deps = manifest["dependencies"]
    assert deps["AT_measured_lande_g_HeI_2S3_2P3"]["used_in_this_calculation"] is True
    assert deps["COL_He2S3_H_spin_exchange_rate"]["used_in_this_calculation"] is False
    assert manifest["policy"].startswith("No missing atomic parameter")
    # Assumptions explicitly bound scope and avoid atmosphere/invention claims.
    text = " ".join(res.assumptions).lower()
    assert "collision model is 'none'" in text
    assert "no planetary atmosphere" in text
    assert "unpolarized" in text
    assert "closed two-term atom" in text
    assert res.uncertainty["quantitative_propagation_available"] is False
    assert res.uncertainty["lande_g_origin"].startswith("DERIVED")
    assert res.atomic_system_summary["model_id"] == "he_i_10830_m2a_nist"
    # JSON serialization roundtrip, finite JSON (no NaN/Infinity tokens).
    payload = res.to_dict()
    assert payload["schema_version"] == "1.0"
    assert payload["calculation_date"] == "2026-12-24"
    assert payload["atomic_model"]["identifier"] == "he_i_10830_m2a_nist"
    assert payload["physical_checks_ok"] is True
    path = tmp_path / "see_result.json"
    res.save(path)
    raw = path.read_text(encoding="utf-8")
    assert "NaN" not in raw and "Infinity" not in raw
    loaded = json.loads(raw)
    assert loaded["system_id"] == res.system_id
    assert len(loaded["density_tensors"]) == len(res.tensors)
    assert loaded["radiation"]["coupling"]["mode"] == "flat_multiplet"
    assert loaded["populations"]["lower_sublevel_populations_normalized_to_lower_trace"]
    with pytest.raises(KeyError):
        res.tensor("lower", 1.0, 1.0, 5, 0)
