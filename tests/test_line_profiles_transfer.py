"""Line-profile, propagation-matrix, slab-transfer and Stokes convention tests."""

from __future__ import annotations

import math
import numpy as np
import pytest

from atomic_physics_engine.atomic_system import HeIAtomicSystem
from atomic_physics_engine.constants import (
    BOLTZMANN_CONSTANT,
    PLANCK_CONSTANT,
    SPEED_OF_LIGHT,
)
from atomic_physics_engine.coordinates import Frame, rotate_stokes_basis
from atomic_physics_engine.errors import ValidationError
from atomic_physics_engine.line_profiles import LineProfileSpec
from atomic_physics_engine.radiation_field import RadiationField, Spectrum
from atomic_physics_engine.radiative_transfer import (
    STOKES_UNIT_NORMALIZED,
    STOKES_UNIT_PHYSICAL,
    build_propagation_matrix,
    check_propagation_matrix_structure,
    linear_polarization_fraction,
    rotate_stokes_profiles,
    solve_homogeneous_slab,
    solve_homogeneous_slab_relative_coefficients,
    stokes_convention_manifest,
)
from atomic_physics_engine.polarized_lines import (
    compute_polarized_line_coefficients,
    _build_dressed_term,
)
from atomic_physics_engine.statistical_equilibrium import (
    solve_statistical_equilibrium,
)


def test_line_profile_parameters_normalization_and_broadening_physics():
    # Doppler normalized profile, real only, width convention Delta_nu_D = nu*v_D/c.
    nu0 = 2.7674e14
    prof_d = LineProfileSpec(
        profile_type="doppler",
        doppler_width_velocity_m_s=10000.0,
    )
    dnu = prof_d.doppler_width_hz(nu0)
    assert dnu == pytest.approx(nu0 * 10000.0 / SPEED_OF_LIGHT.value, rel=1e-14)
    grid = np.linspace(nu0 - 8 * dnu, nu0 + 8 * dnu, 40001)
    vals = prof_d.profile_values(grid, nu0)
    assert np.max(np.abs(vals.imag)) == 0.0
    assert np.trapezoid(vals.real, grid) == pytest.approx(1.0, abs=1e-8)
    assert prof_d.profile_values(np.array([nu0]), nu0).real[0] == pytest.approx(
        1.0 / (math.sqrt(math.pi) * dnu), rel=1e-14
    )

    # Voigt with natural broadening: Lorentz HWHM = (Gamma_u+Gamma_l)/(4pi).
    prof_v = LineProfileSpec(
        doppler_width_velocity_m_s=10000.0,
        include_natural_broadening=True,
        lower_natural_rate_s_inv=2.0e6,
        extra_lorentz_hwhm_hz=3.0e5,
    )
    A_u = 1.0e7
    expected_hwhm = (A_u + 2.0e6) / (4.0 * math.pi) + 3.0e5
    assert prof_v.lorentz_hwhm_hz(A_u) == pytest.approx(expected_hwhm, rel=1e-14)
    grid_v = np.linspace(nu0 - 25 * dnu, nu0 + 25 * dnu, 80001)
    vals_v = prof_v.profile_values(grid_v, nu0, upper_decay_rate_s_inv=A_u)
    assert np.trapezoid(vals_v.real, grid_v) == pytest.approx(1.0, rel=2e-4)
    # Faddeeva w(x+ia) has real part = Voigt profile and imaginary part =
    # dispersion (Hilbert transform).  In the small-damping limit its imaginary
    # part approaches the Dawson function (order 0.6 of peak at a ~ 1e-4).
    imag_max = float(np.max(np.abs(vals_v.imag)))
    real_max = float(np.max(np.abs(vals_v.real)))
    assert imag_max > 0.5 * real_max
    # Imaginary part is odd about line center (dispersion shape).
    center_idx = int(np.argmin(np.abs(grid_v - nu0)))
    assert abs(vals_v.imag[center_idx]) < 1e-12 * imag_max + 1e-20
    # In pure Gaussian "doppler" mode the dispersion term is explicitly zero.
    prof_g = LineProfileSpec(
        profile_type="doppler",
        doppler_width_velocity_m_s=10000.0,
        include_natural_broadening=True,
    )
    assert (
        np.max(
            np.abs(prof_g.profile_values(grid_v, nu0, upper_decay_rate_s_inv=A_u).imag)
        )
        == 0.0
    )
    prof_no_nat = LineProfileSpec(
        doppler_width_velocity_m_s=10000.0,
        include_natural_broadening=False,
    )
    assert prof_no_nat.lorentz_hwhm_hz(A_u) == 0.0
    # Explicit lower coherence-pair rate overrides natural combination.
    assert prof_no_nat.profile_values(
        np.array([nu0]), nu0, upper_decay_rate_s_inv=1e7, lower_decay_rate_s_inv=2e7
    )[0].imag == pytest.approx(0.0, abs=1e-14)
    # Doppler form wofz(x+i0) real equals Gaussian; imag nonzero Dawson.
    assert np.max(np.abs(vals_v.real - prof_d.profile_values(grid_v, nu0).real)) < 0.05

    # Thermal Doppler width: sqrt(2 k T/m), plus microturbulent in quadrature.
    T = 5000.0
    mass = 6.646e-27
    vt = math.sqrt(2.0 * BOLTZMANN_CONSTANT.value * T / mass)
    th = LineProfileSpec(
        temperature_K=T,
        atomic_mass_kg=mass,
        microturbulent_velocity_m_s=3000.0,
        include_natural_broadening=False,
    )
    assert th.doppler_velocity_m_s == pytest.approx(math.hypot(vt, 3000.0), rel=1e-14)
    th2 = LineProfileSpec(
        temperature_K=T / 4.0,
        atomic_mass_kg=mass,
        include_natural_broadening=False,
    )
    assert th2.doppler_velocity_m_s == pytest.approx(vt / 2.0, rel=1e-14)

    # Bulk velocity convention: positive receding -> redshift (lower frequency).
    shifted = LineProfileSpec(
        doppler_width_velocity_m_s=10000.0,
        bulk_velocity_m_s=100000.0,
        include_natural_broadening=False,
    )
    nu_c = shifted.shifted_center_frequency_hz(nu0)
    assert nu_c < nu0
    assert nu_c == pytest.approx(
        nu0 / (1.0 + 100000.0 / SPEED_OF_LIGHT.value), rel=1e-15
    )
    prof_peak = shifted.profile_values(np.array([nu_c]), nu0)
    assert prof_peak.real[0] == pytest.approx(
        1.0 / (math.sqrt(math.pi) * shifted.doppler_width_hz(nu0)), rel=1e-12
    )
    rel_spec = LineProfileSpec(
        doppler_width_velocity_m_s=10000.0,
        bulk_velocity_m_s=100000.0,
        include_natural_broadening=False,
        relativistic_doppler=True,
    )
    beta = 100000.0 / SPEED_OF_LIGHT.value
    assert rel_spec.shifted_center_frequency_hz(nu0) == pytest.approx(
        nu0 * math.sqrt((1 - beta) / (1 + beta)), rel=1e-15
    )
    # Invalid inputs rejected explicitly.
    with pytest.raises(ValidationError):
        LineProfileSpec(include_natural_broadening=True)  # no width at all
    with pytest.raises(ValidationError):
        LineProfileSpec(
            doppler_width_velocity_m_s=1000.0,
            temperature_K=5000.0,
            atomic_mass_kg=mass,
        )
    with pytest.raises(ValidationError):
        LineProfileSpec(
            doppler_width_velocity_m_s=1000.0,
            microturbulent_velocity_m_s=10.0,
        )
    with pytest.raises(ValidationError):
        LineProfileSpec(temperature_K=5000.0)
    with pytest.raises(ValidationError):
        LineProfileSpec(doppler_width_velocity_m_s=-1.0)
    with pytest.raises(ValidationError):
        LineProfileSpec(doppler_width_velocity_m_s=1.0, profile_type="lorentz")


def test_propagation_matrix_convention_structure_and_validation():
    K = build_propagation_matrix(1.0, 0.1, 0.2, 0.3, -0.4, 0.5, -0.6)
    expected = np.array(
        [
            [1.0, 0.1, 0.2, 0.3],
            [0.1, 1.0, -0.6, -0.5],
            [0.2, 0.6, 1.0, -0.4],
            [0.3, 0.5, 0.4, 1.0],
        ]
    )
    assert np.allclose(K, expected)
    info = check_propagation_matrix_structure(K)
    assert info["absorptive_symmetric"] is True
    assert info["polarization_coupling_antisymmetric"] is True
    assert info["matches_eq065_pattern"] is True
    assert info["diagonal_mean_abs_error"] < 1e-15
    assert info["eq065_pattern_reconstruction_error"] < 1e-15
    # Symmetric absorptive part and antisymmetric magneto-optical block.
    assert (
        np.max(
            np.abs(
                0.5 * (K + K.T)
                - np.array(
                    [
                        [1, 0.1, 0.2, 0.3],
                        [0.1, 1, 0, 0],
                        [0.2, 0, 1, 0],
                        [0.3, 0, 0, 1],
                    ]
                )
            )
        )
        < 1e-15
    )
    expected_antisym = np.array(
        [
            [0, 0, 0, 0],
            [0, 0, -0.6, -0.5],
            [0, 0.6, 0, -0.4],
            [0, 0.5, 0.4, 0],
        ]
    )
    assert np.max(np.abs(0.5 * (K - K.T) - expected_antisym)) < 1e-15
    # Array stack shape.
    Karr = build_propagation_matrix(
        np.ones(5),
        np.zeros(5),
        np.zeros(5),
        np.zeros(5),
        np.zeros(5),
        np.zeros(5),
        np.zeros(5),
    )
    assert Karr.shape == (5, 4, 4)
    assert np.allclose(Karr[:, 0, 0], 1.0)
    manifest = stokes_convention_manifest()
    assert manifest["stokes_order"] == ["I", "Q", "U", "V"]
    assert "EQ-063a" in manifest["stokes_definition"]
    assert manifest["propagation_matrix_pattern"][1][2] == "rho_V"
    assert STOKES_UNIT_PHYSICAL.startswith("W m^-2")
    assert "dimensionless" in STOKES_UNIT_NORMALIZED
    with pytest.raises(ValidationError):
        build_propagation_matrix(np.ones(3), 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    with pytest.raises(ValidationError):
        build_propagation_matrix(float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    with pytest.raises(ValidationError):
        check_propagation_matrix_structure(np.eye(3))


def test_homogeneous_slab_analytic_limits_lte_and_relative_transfer():
    # No-line / zero-length pass-through.
    K0 = np.zeros((4, 4))
    boundary = np.array([2.0, 0.3, -0.1, 0.05])
    r0 = solve_homogeneous_slab(K0, np.zeros(4), length_m=1.0, boundary=boundary)
    assert np.allclose(r0["stokes"][0], boundary)
    rL0 = solve_homogeneous_slab(
        K0, np.array([1.0, 2.0, 3.0, 4.0]), length_m=0.0, boundary=boundary
    )
    assert np.allclose(rL0["stokes"][0], boundary)

    # Scalar absorption + emission exact solution.
    eta = 2.0
    j = 3.0
    I0 = 4.0
    L = 0.7
    Kscalar = np.diag([eta, eta, eta, eta])
    jvec = np.array([j, 0.0, 0.0, 0.0])
    r = solve_homogeneous_slab(
        Kscalar, jvec, length_m=L, boundary=np.array([I0, 0.0, 0.0, 0.0])
    )
    expected_I = I0 * math.exp(-eta * L) + (j / eta) * (1.0 - math.exp(-eta * L))
    assert r["stokes"][0, 0] == pytest.approx(expected_I, rel=1e-12)
    assert np.allclose(r["stokes"][0, 1:], 0.0, atol=1e-15)
    # Polarized dichroism analytic along Q eigen-axis (I0 Q=1 chosen normalized state? linear math).
    Kq = build_propagation_matrix(2.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0)
    rq = solve_homogeneous_slab(
        Kq, np.zeros(4), length_m=0.4, boundary=np.array([1.0, 0.0, 0.0, 0.0])
    )
    # d/ds S=-K S with boundary (I=1,Q=0); analytic solution.
    # solve exact via matrix exponential of -K*L independently
    S_expected = __import__("scipy.linalg", fromlist=["expm"]).expm(
        -Kq * 0.4
    ) @ np.array([1, 0, 0, 0])
    assert np.allclose(rq["stokes"][0], S_expected, atol=1e-13)
    # Pure LTE Kirchhoff source: unpolarized eta, j=eta*B, boundary B => constant B.
    T = 6000.0
    nu = 2.767e14
    Bnu = (
        2.0
        * PLANCK_CONSTANT.value
        * nu**3
        / SPEED_OF_LIGHT.value**2
        / (math.exp(PLANCK_CONSTANT.value * nu / (BOLTZMANN_CONSTANT.value * T)) - 1.0)
    )
    KL = build_propagation_matrix(1.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    jL = np.array([1.7 * Bnu, 0.0, 0.0, 0.0])
    rLTE = solve_homogeneous_slab(
        KL, jL, length_m=2.0, boundary=np.array([Bnu, 0.0, 0.0, 0.0])
    )
    assert rLTE["stokes"][0, 0] == pytest.approx(Bnu, rel=1e-12)
    assert np.max(np.abs(rLTE["stokes"][0, 1:])) < 1e-12 * Bnu
    # Relative coefficient helper reproduces same solution for eta_abs=K entries, no stim.
    N = 5
    eta_arr = np.zeros((4, N))
    eta_arr[0] = eta
    eta_arr[1] = 0.2
    eps_arr = np.zeros((4, N))
    eps_arr[0] = j
    rho_arr = np.zeros((3, N))
    rel = solve_homogeneous_slab_relative_coefficients(
        eta_arr,
        np.zeros_like(eta_arr),
        rho_arr,
        eps_arr,
        boundary=np.array([I0, 0.0, 0.0, 0.0]),
        tau=eta * L,
    )
    exact_rel = solve_homogeneous_slab(
        build_propagation_matrix(2.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0),
        np.array([j, 0.0, 0.0, 0.0]),
        length_m=eta * L / max(eta, 0.0) if False else L,
        boundary=np.array([I0, 0.0, 0.0, 0.0]),
    )
    # Boundary/units comparison: helper scales K by max eta=2 and length=tau=eta*L;
    # j_hat*tau = eps/max_eta * tau = j*L; K_hat*tau = K*L.  Exact match.
    assert np.allclose(rel["stokes"], exact_rel["stokes"][0], atol=1e-12)
    with pytest.raises(ValidationError):
        solve_homogeneous_slab(Kscalar, jvec, length_m=-1.0, boundary=boundary)
    with pytest.raises(ValidationError):
        solve_homogeneous_slab(np.eye(3), jvec, length_m=1.0, boundary=boundary)
    with pytest.raises(ValidationError):
        solve_homogeneous_slab(Kscalar, jvec, length_m=1.0, boundary=np.zeros(3))
    with pytest.raises(ValidationError):
        solve_homogeneous_slab_relative_coefficients(
            eta_arr,
            np.zeros_like(eta_arr),
            rho_arr,
            eps_arr,
            boundary=np.zeros((3, N)),
            tau=1.0,
        )


def test_stokes_rotation_and_polarization_fraction():
    Q = np.array([1.0, 0.5, -0.2])
    U = np.array([0.2, -0.3, 0.4])
    Q2, U2 = rotate_stokes_profiles(Q, U, math.pi / 2.0)
    assert np.allclose(Q2, -Q)
    assert np.allclose(U2, -U)
    Q45, U45 = rotate_stokes_profiles(Q, U, math.pi / 4.0)
    assert np.allclose(Q45, U)
    assert np.allclose(U45, -Q)
    # Compare with coordinates.rotate_stokes_basis per point.
    for q, u in zip(Q, U):
        q2, u2 = rotate_stokes_basis(q, u, 0.37)
        qq, uu = rotate_stokes_profiles(np.array([q]), np.array([u]), 0.37)
        assert qq[0] == pytest.approx(q2, abs=1e-14)
        assert uu[0] == pytest.approx(u2, abs=1e-14)
    frac = linear_polarization_fraction(Q, U, np.array([2.0, 0.0, 1.0]))
    assert frac[0] == pytest.approx(math.hypot(1.0, 0.2) / 2.0)
    assert np.isnan(frac[1])
    # Fraction invariant under sky-basis rotation.
    Qr, Ur = rotate_stokes_profiles(Q, U, 0.61)
    I = np.array([2.0, 3.0, 4.0])
    assert np.allclose(
        linear_polarization_fraction(Qr, Ur, I),
        linear_polarization_fraction(Q, U, I),
        atol=1e-14,
    )


def test_line_coefficients_isotropic_unpolarized_limits_detailed_balance_and_scaling():
    system = HeIAtomicSystem.load_default()
    # Isotropic unpolarized radiation, B=0: only Stokes I nonzero.
    rad_iso = RadiationField.uniform_isotropic(Spectrum.constant_occupation(1.0e-4))
    res = solve_statistical_equilibrium(
        rad_iso, atomic_system=system, magnetic_field_T=[0, 0, 0]
    )
    nu_grid = np.array([2.7673e14, 2.7674e14, 2.7675e14])
    prof = LineProfileSpec(
        doppler_width_velocity_m_s=5000.0, include_natural_broadening=True
    )
    for density in (1.0e15, 2.0e15):
        coef = compute_polarized_line_coefficients(
            density_result=res,
            atomic_system=system,
            magnetic_field_T=0.0,
            frequency_grid_hz=nu_grid,
            number_density_m3=density,
            line_profile=prof,
            quantization_frame=rad_iso.frame,
            line_of_sight_world=[0, 0, 1],
            north_hint_world=[1, 0, 0],
        )
        Q_scale = max(float(np.max(np.abs(coef.eta_net[0]))), 1e-300)
        assert np.max(np.abs(coef.emission[1:])) <= 1e-10 * max(
            float(np.max(np.abs(coef.emission[0]))), 1e-300
        )
        assert np.max(np.abs(coef.eta_net[1:])) <= 1e-10 * Q_scale
        assert np.max(np.abs(coef.rho_net)) <= 1e-10 * Q_scale
        if density == 1.0e15:
            base = coef
        else:
            assert np.allclose(coef.emission, 2.0 * base.emission, rtol=1e-12)
            assert np.allclose(coef.eta_net, 2.0 * base.eta_net, rtol=1e-12)
            assert np.allclose(coef.rho_net, 2.0 * base.rho_net, rtol=1e-12, atol=1e-30)

    # Full unpolarized LTE Boltzmann density matrix: Stokes-wise Kirchhoff
    # emission/eta_net = Planck B_nu at line centers.
    T = 5000.0
    cm_to_J = PLANCK_CONSTANT.value * SPEED_OF_LIGHT.value * 100.0
    E0 = min(st.energy_cm for st in system.lower_states) * cm_to_J
    rho_l = np.zeros((3, 3), dtype=complex)
    rho_u = np.zeros((9, 9), dtype=complex)
    for st in system.lower_states:
        rho_l[st.block_index, st.block_index] = math.exp(
            -(st.energy_cm * cm_to_J - E0) / (BOLTZMANN_CONSTANT.value * T)
        )
    for st in system.upper_states:
        rho_u[st.block_index, st.block_index] = math.exp(
            -(st.energy_cm * cm_to_J - E0) / (BOLTZMANN_CONSTANT.value * T)
        )
    line_freqs = np.array([system.transitions[J].frequency_Hz for J in (0.0, 1.0, 2.0)])
    prof_lte = LineProfileSpec(
        doppler_width_velocity_m_s=2000.0, include_natural_broadening=True
    )
    coef_lte = compute_polarized_line_coefficients(
        atomic_system=system,
        rho_lower=rho_l,
        rho_upper=rho_u,
        magnetic_field_T=0.0,
        frequency_grid_hz=line_freqs,
        number_density_m3=1.0,
        line_profile=prof_lte,
        quantization_frame=Frame.world(),
        line_of_sight_world=[0, 0, 1],
        north_hint_world=[1, 0, 0],
    )
    for i, nu in enumerate(line_freqs):
        Bnu = (
            2.0
            * PLANCK_CONSTANT.value
            * nu**3
            / SPEED_OF_LIGHT.value**2
            / (
                math.exp(PLANCK_CONSTANT.value * nu / (BOLTZMANN_CONSTANT.value * T))
                - 1.0
            )
        )
        ratio = coef_lte.emission[0, i] / coef_lte.eta_net[0, i]
        assert ratio == pytest.approx(Bnu, rel=1e-5)
        assert abs(coef_lte.eta_net[1, i]) < 1e-10 * abs(coef_lte.eta_net[0, i])
        assert abs(coef_lte.emission[3, i]) < 1e-10 * abs(coef_lte.emission[0, i])

    # Invalid inputs rejected.
    with pytest.raises(ValidationError):
        compute_polarized_line_coefficients(
            density_result=res,
            atomic_system=system,
            magnetic_field_T=0.0,
            frequency_grid_hz=[-1.0],
            number_density_m3=1e15,
            line_profile=prof,
            line_of_sight_world=[0, 0, 1],
        )
    with pytest.raises(ValidationError):
        compute_polarized_line_coefficients(
            density_result=res,
            atomic_system=system,
            magnetic_field_T=0.0,
            frequency_grid_hz=nu_grid,
            number_density_m3=0.0,
            line_profile=prof,
            line_of_sight_world=[0, 0, 1],
        )
    with pytest.raises(ValidationError):
        compute_polarized_line_coefficients(
            density_result=res,
            atomic_system=system,
            magnetic_field_T=1.0e-4,
            frequency_grid_hz=nu_grid,
            number_density_m3=1e15,
            line_profile=prof,
            line_of_sight_world=[0, 0, 1],
        )  # B mismatch with density_result recorded field (0)
    non_hermitian_lower = np.eye(3, dtype=complex) * 0.1
    non_hermitian_lower[0, 1] = 0.01j  # conjugate entry absent -> non-Hermitian
    with pytest.raises(ValidationError):
        compute_polarized_line_coefficients(
            atomic_system=system,
            rho_lower=non_hermitian_lower,
            rho_upper=np.diag(np.ones(9)),
            magnetic_field_T=0.0,
            frequency_grid_hz=nu_grid,
            number_density_m3=1e15,
            line_profile=prof,
            line_of_sight_world=[0, 0, 1],
        )
    with pytest.raises(ValidationError):
        compute_polarized_line_coefficients(
            atomic_system=system,
            density_result=res,
            magnetic_field_T=0.0,
            frequency_grid_hz=nu_grid,
            number_density_m3=1e15,
            line_profile=prof,
            quantization_frame=Frame.world(),
            line_of_sight_world=[0, 0, 1],
            observer_frame_object=Frame.world(),
        )  # both observer specs


def test_line_coefficients_sky_basis_and_global_rotation_covariance():
    system = HeIAtomicSystem.load_default()
    # Anisotropic radiation + magnetic field so all polarization sectors exist.
    rad = RadiationField.collimated_beam(
        [math.sin(math.radians(60)), 0.0, math.cos(math.radians(60))],
        Spectrum.constant_occupation(0.01),
        dilution=0.01,
    )
    res = solve_statistical_equilibrium(
        rad, atomic_system=system, magnetic_field_T=[2.0e-4, 1.5e-4, 4.0e-4]
    )
    B_T = float(np.linalg.norm([2.0e-4, 1.5e-4, 4.0e-4]))
    quant = Frame.from_z_axis(
        "magn", rad.frame.axes @ np.array([2.0e-4, 1.5e-4, 4.0e-4])
    )
    nu = np.linspace(2.76732e14, 2.76764e14, 21)
    prof = LineProfileSpec(
        doppler_width_velocity_m_s=12000.0, include_natural_broadening=True
    )
    # Two observer sky bases rotated by 90 deg about LOS=z.
    c1 = compute_polarized_line_coefficients(
        density_result=res,
        atomic_system=system,
        magnetic_field_T=B_T,
        frequency_grid_hz=nu,
        number_density_m3=1.0e15,
        line_profile=prof,
        quantization_frame=quant,
        line_of_sight_world=[0, 0, 1],
        north_hint_world=[1, 0, 0],
    )
    c2 = compute_polarized_line_coefficients(
        density_result=res,
        atomic_system=system,
        magnetic_field_T=B_T,
        frequency_grid_hz=nu,
        number_density_m3=1.0e15,
        line_profile=prof,
        quantization_frame=quant,
        line_of_sight_world=[0, 0, 1],
        north_hint_world=[0, 1, 0],
    )
    # Observer frame rotated +90 deg around z: Q,U flip sign; I,V unchanged.
    for arr1, arr2 in (
        (c1.eta_net, c2.eta_net),
        (c1.emission, c2.emission),
    ):
        assert np.allclose(arr1[0], arr2[0], rtol=1e-11, atol=1e-25)
        assert np.allclose(arr1[1], -arr2[1], rtol=1e-10, atol=1e-25)
        assert np.allclose(arr1[2], -arr2[2], rtol=1e-10, atol=1e-25)
        assert np.allclose(arr1[3], arr2[3], rtol=1e-11, atol=1e-25)
    assert np.max(np.abs(c1.rho_net[0] + c2.rho_net[0])) < 1e-10 * max(
        1.0, float(np.max(np.abs(c1.rho_net[0])))
    )
    assert np.max(np.abs(c1.rho_net[1] + c2.rho_net[1])) < 1e-10 * max(
        1.0, float(np.max(np.abs(c1.rho_net[1])))
    )
    assert np.max(np.abs(c1.rho_net[2] - c2.rho_net[2])) < 1e-10 * max(
        1.0, float(np.max(np.abs(c1.rho_net[2])))
    )
