"""Tests for configurable radiation fields, spectra and tensor moments (radiation/SEE stage)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from atomic_physics_engine.constants import PLANCK_CONSTANT, SPEED_OF_LIGHT
from atomic_physics_engine.coordinates import Frame, angular_tensor_function
from atomic_physics_engine.errors import ValidationError
from atomic_physics_engine.radiation_field import (
    DirectionalComponent,
    IsotropicBackground,
    LimbDarkening,
    RadiationField,
    Spectrum,
    StokesBoundary,
    cartesian_field_tensor_from_radiation_moments,
    intensity_from_occupation,
    occupation_from_intensity,
    planck_specific_intensity,
)

FREQ = 2.767e14  # near He I 10830 vacuum frequency


def test_spectrum_occupation_planck_and_tabulated_rules():
    I = 1.0e-8
    n = occupation_from_intensity(FREQ, I)
    I2 = intensity_from_occupation(FREQ, n)
    assert I2 == pytest.approx(I, rel=1e-14)
    T = 1500.0
    spec = Spectrum.blackbody(T)
    I_bb = spec.intensity_at(FREQ)
    assert I_bb == pytest.approx(planck_specific_intensity(FREQ, T), rel=1e-14)
    x = PLANCK_CONSTANT.value * FREQ / (1.380649e-23 * T)
    n_expected = 1.0 / math.expm1(x)
    assert spec.occupation_at(FREQ) == pytest.approx(n_expected, rel=1e-12)
    # Explicit dilution multiplies intensity and occupation.
    diluted = Spectrum.blackbody(T, dilution=0.25)
    assert diluted.intensity_at(FREQ) == pytest.approx(0.25 * I_bb, rel=1e-14)
    assert diluted.occupation_at(FREQ) == pytest.approx(0.25 * n_expected, rel=1e-12)
    # Constant occupation roundtrip.
    cs = Spectrum.constant_occupation(1.0e-4)
    assert cs.occupation_at(FREQ) == pytest.approx(1.0e-4, rel=1e-14)
    assert cs.intensity_at(FREQ) == pytest.approx(
        intensity_from_occupation(FREQ, 1.0e-4), rel=1e-14
    )
    # Tabulated interpolation and no silent extrapolation.
    freqs = np.array([0.9 * FREQ, 1.0 * FREQ, 1.1 * FREQ])
    vals = np.array([1.0, 2.0, 3.0])
    tab = Spectrum.from_intensity(freqs, vals)
    assert tab.intensity_at(FREQ) == pytest.approx(2.0, rel=1e-14)
    assert tab.intensity_at(0.95 * FREQ) == pytest.approx(1.5, rel=1e-12)
    with pytest.raises(ValidationError):
        tab.intensity_at(1.2 * FREQ)
    with pytest.raises(ValidationError):
        tab.intensity_at(0.8 * FREQ)
    # scaled copies retain immutability and multiply occupation.
    sc = cs.scaled(0.5, note="test scale")
    assert sc.occupation_at(FREQ) == pytest.approx(0.5e-4, rel=1e-14)
    with pytest.raises(ValidationError):
        Spectrum.constant_occupation(-1.0)
    with pytest.raises(ValidationError):
        Spectrum.from_intensity([1.0, 1.0], [1.0, 2.0])
    with pytest.raises(ValidationError):
        Spectrum.from_occupation([0.0, 1.0], [1.0, 1.0])
    with pytest.raises(ValueError):
        tab.frequency_hz[0] = 1.0  # read-only array protects immutable spectrum


def test_limb_darkening_laws_and_validation():
    mu = np.array([0.0, 0.5, 1.0])
    assert np.allclose(LimbDarkening.uniform().evaluate(mu), [1.0, 1.0, 1.0])
    lin = LimbDarkening.linear(0.6)
    assert np.allclose(lin.evaluate(mu), 1.0 - 0.6 * (1.0 - mu))
    quad = LimbDarkening.quadratic(0.4, 0.2)
    assert np.allclose(quad.evaluate(mu), 1.0 - 0.4 * (1 - mu) - 0.2 * (1 - mu) ** 2)
    poly = LimbDarkening.polynomial([1.0, -0.3, 0.1])
    assert np.allclose(poly.evaluate(mu), 1.0 - 0.3 * (1 - mu) + 0.1 * (1 - mu) ** 2)
    call = LimbDarkening.from_callable(lambda m: 0.7 + 0.3 * np.asarray(m))
    assert call.evaluate(1.0) == pytest.approx(1.0)
    with pytest.raises(ValidationError):
        LimbDarkening.linear(1.5)  # negative at limb
    with pytest.raises(ValidationError):
        LimbDarkening.polynomial([0.9])  # f(1)!=1
    with pytest.raises(ValidationError):
        LimbDarkening.from_callable(lambda m: 0.5 + 0.0 * np.asarray(m))
    with pytest.raises(ValidationError):
        lin.evaluate([-0.1])


def test_beam_radiation_tensors_equal_eq024_eq026_eq027():
    spec = Spectrum.constant_occupation(1.0e-4)
    for theta in [
        0.0,
        30.0,
        math.degrees(math.acos(1.0 / math.sqrt(3.0))),
        90.0,
        180.0,
    ]:
        th = math.radians(theta)
        n = np.array([math.sin(th), 0.0, math.cos(th)])
        W = 0.01
        field = RadiationField.collimated_beam(n, spec, dilution=W)
        rt = field.tensors_at(FREQ)
        j00_expected = W * spec.intensity_at(FREQ)
        assert rt.mean_intensity_J00 == pytest.approx(j00_expected, rel=1e-13)
        assert rt.nbar == pytest.approx(W * 1.0e-4, rel=1e-12)
        assert rt.anisotropy_ratio == pytest.approx(
            (3 * math.cos(th) ** 2 - 1) / 2, abs=1e-13
        )
        for (K, Q), val in rt.J.items():
            expected = j00_expected * complex(
                angular_tensor_function(K, Q, n[None, :]).reshape(())
            )
            assert val == pytest.approx(
                expected, abs=1e-14 * max(1.0e-15, j00_expected)
            )
        assert rt.hermiticity_error() < 1e-12
        # Cartesian field coherency for a beam: Omega I (I - n n^T)
        expected_C = (
            4 * math.pi * W * spec.intensity_at(FREQ) * (np.eye(3) - np.outer(n, n))
        )
        assert np.max(np.abs(rt.C_cartesian - expected_C)) < 1e-12 * np.max(
            np.abs(expected_C)
        )
        # Reconstruction from J^0_0,J^2_Q must agree with direct C.
        C_rec = cartesian_field_tensor_from_radiation_moments(rt.J)
        assert np.max(np.abs(C_rec - rt.C_cartesian)) < 1e-12 * np.max(
            np.abs(expected_C)
        )
    # Validation of beam arguments.
    with pytest.raises(ValidationError):
        RadiationField.collimated_beam(
            [1, 0, 0], spec, dilution=0.1, solid_angle_sr=1.0
        )
    with pytest.raises(ValidationError):
        RadiationField.collimated_beam([1, 0, 0], spec, dilution=1.2)
    with pytest.raises(ValidationError):
        RadiationField.collimated_beam([0, 0, 0], spec, dilution=0.1)


def test_isotropic_hemisphere_symmetric_fields_and_zero_field():
    spec = Spectrum.constant_occupation(1.0e-4)
    iso = RadiationField.uniform_isotropic(spec)
    rt_iso = iso.tensors_at(FREQ)
    I = spec.intensity_at(FREQ)
    assert rt_iso.mean_intensity_J00 == pytest.approx(I, rel=1e-13)
    assert rt_iso.nbar == pytest.approx(1e-4, rel=1e-13)
    for (K, Q), val in rt_iso.J.items():
        if K > 0:
            assert abs(val) < 1e-14 * I
    assert rt_iso.anisotropy_ratio == 0.0
    assert rt_iso.is_axisymmetric_about_z()
    assert (
        np.max(np.abs(rt_iso.C_cartesian - (8 * math.pi / 3) * I * np.eye(3)))
        < 1e-12 * I
    )
    # Uniform hemisphere about z: J00=I/2 and quadrupole vanishes (EQ-027).
    hem = RadiationField.uniform_hemisphere([0, 0, 1], spec, n_mu=20, n_phi=24)
    rt_hem = hem.tensors_at(FREQ)
    assert rt_hem.mean_intensity_J00 == pytest.approx(0.5 * I, rel=1e-12)
    assert rt_hem.anisotropy_ratio == pytest.approx(0.0, abs=1e-12)
    for (K, Q), val in rt_hem.J.items():
        if K > 0:
            assert abs(val) < 1e-12 * I
    # Six equal beams along +/-x,+/-y,+/-z are cubic-symmetric: quadrupole zero.
    dirs = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
    comps = [
        DirectionalComponent(d, math.pi / 3, spec, label=f"cube_{i}")
        for i, d in enumerate(dirs)
    ]
    cube = RadiationField.from_components(comps)
    rt_cube = cube.tensors_at(FREQ)
    for (K, Q), val in rt_cube.J.items():
        if K == 2:
            assert abs(val) < 1e-12 * rt_cube.mean_intensity_J00
    # Rotating that symmetric field leaves tensors unchanged (zero quadrupole).
    mag = Frame.from_z_axis("rot", [1, 2, 3])
    rt_cube_rot = cube.in_frame(mag).tensors_at(FREQ)
    assert abs(rt_cube_rot.mean_intensity_J00 - rt_cube.mean_intensity_J00) < 1e-13 * I
    for K, Q in rt_cube.J:
        assert abs(rt_cube_rot.J[(K, Q)] - rt_cube.J[(K, Q)]) < 1e-13 * I
    # Zero radiation spectrum produces exactly zero tensors (solver later reports non-uniqueness).
    zero_spec = Spectrum.constant_occupation(0.0)
    zero = RadiationField.collimated_beam([0, 0, 1], zero_spec, dilution=0.1)
    rt_zero = zero.tensors_at(FREQ)
    assert all(abs(v) == 0.0 for v in rt_zero.J.values())
    assert rt_zero.nbar == 0.0
    with pytest.raises(ValidationError):
        RadiationField()


def test_frequency_dependence_and_precomputed_tensor_table():
    freqs = np.array([FREQ * 0.999, FREQ, FREQ * 1.001])
    Ivals = np.array([1.0, 2.0, 4.0]) * 1e-8
    spec = Spectrum.from_intensity(freqs, Ivals)
    field = RadiationField.collimated_beam([1, 0, 0], spec, dilution=0.2)
    spec_tensors = field.tensor_spectrum(freqs)
    for idx, nu in enumerate(freqs):
        sample = field.tensors_at(nu)
        assert sample.nbar == pytest.approx(0.2 * spec.occupation_at(nu), rel=1e-12)
        assert spec_tensors.at_index(idx).nbar == pytest.approx(sample.nbar, rel=1e-14)
    # Precomputed J^K_Q table reproduces tensors/C at grid frequencies and interpolates.
    pre = RadiationField.from_precomputed_tensors(freqs, spec_tensors.J)
    mid = pre.tensors_at(FREQ)
    direct_mid = field.tensors_at(FREQ)
    assert mid.nbar == pytest.approx(direct_mid.nbar, rel=1e-13)
    assert np.max(np.abs(mid.C_cartesian - direct_mid.C_cartesian)) < 1e-13 * 1e-8
    # Rotated precomputed table matches rotating the physical field.
    mag = Frame.from_z_axis("mag", [0, 1, 0])
    pre_rot = pre.in_frame(mag).tensors_at(FREQ)
    direct_rot = field.in_frame(mag).tensors_at(FREQ)
    assert pre_rot.anisotropy_ratio == pytest.approx(-0.5, abs=1e-12)
    assert np.max(np.abs(pre_rot.C_cartesian - direct_rot.C_cartesian)) < 1e-13 * 1e-8
    with pytest.raises(ValidationError):
        pre.tensors_at(freqs[-1] * 1.01)
    # kmax=0 returns only scalar moment without error.
    only0 = field.tensors_at(FREQ, kmax=0)
    assert set(only0.J) == {(0, 0)}
    with pytest.raises(ValidationError):
        field.tensors_at(FREQ, kmax=1)


def test_stellar_disk_quadrature_analytic_limits_and_convergence():
    spec = Spectrum.constant_occupation(1.0e-4)
    # Uniform disk of angular radius 60 deg: analytic w = cos(a)(1+cos a)/2.
    alpha = math.radians(60.0)
    disk = RadiationField.stellar_disk([0, 0, 1], alpha, spec, n_mu=20, n_phi=16)
    rt = disk.tensors_at(FREQ)
    assert rt.anisotropy_ratio == pytest.approx(
        math.cos(alpha) * (1 + math.cos(alpha)) / 2, abs=1e-12
    )
    assert rt.mean_intensity_J00 == pytest.approx(
        (1 - math.cos(alpha)) / 2 * spec.intensity_at(FREQ), rel=1e-12
    )
    assert rt.is_axisymmetric_about_z()
    # Small disk converges to a diluted beam with W=Omega/4pi = (1-cos alpha)/2.
    small_alpha = 1e-3
    disk_small = RadiationField.stellar_disk(
        [1, 2, 3], small_alpha, spec, n_mu=16, n_phi=32
    )
    W = (1 - math.cos(small_alpha)) / 2
    n_center = np.array([1.0, 2.0, 3.0]) / math.sqrt(14.0)
    beam = RadiationField.collimated_beam(n_center, spec, dilution=W)
    rt_d = disk_small.tensors_at(FREQ)
    rt_b = beam.tensors_at(FREQ)
    assert rt_d.nbar == pytest.approx(rt_b.nbar, rel=1e-12)
    # anisotropy_ratio is J^2_0/J^0_0 along frame z, so for tilted center it is P2(n_z).
    assert rt_d.anisotropy_ratio == pytest.approx(
        (3.0 * n_center[2] ** 2 - 1.0) / 2.0, abs=1e-5
    )
    # In a frame with z along the center direction it approaches the beam value 1.
    center_frame = Frame.from_z_axis("center", n_center)
    assert disk_small.in_frame(center_frame).tensors_at(
        FREQ
    ).anisotropy_ratio == pytest.approx(1.0, abs=1e-5)
    assert np.max(np.abs(rt_d.C_cartesian - rt_b.C_cartesian)) < 5e-5 * np.max(
        np.abs(rt_b.C_cartesian)
    )
    # Convergence under quadrature refinement for linear limb darkening.
    alpha2 = math.radians(10.0)
    ld = LimbDarkening.linear(0.6)
    disk_lo = RadiationField.stellar_disk([0, 0, 1], alpha2, spec, ld, n_mu=6, n_phi=8)
    disk_hi = RadiationField.stellar_disk(
        [0, 0, 1], alpha2, spec, ld, n_mu=20, n_phi=24
    )
    lo = disk_lo.tensors_at(FREQ)
    hi = disk_hi.tensors_at(FREQ)
    assert lo.mean_intensity_J00 == pytest.approx(hi.mean_intensity_J00, rel=1e-9)
    assert abs(lo.anisotropy_ratio - hi.anisotropy_ratio) < 1e-5
    assert 0.0 < hi.anisotropy_ratio < 1.0
    # Finite disk is unpolarized scalar field: only K=0,2 moments; Hermiticity holds.
    assert hi.hermiticity_error() < 1e-12
    # Absolute intensity_law path (frequency-dependent CLV sampled to tables).
    freq_grid = np.array([FREQ * 0.999, FREQ, FREQ * 1.001])
    law_field = RadiationField.stellar_disk(
        [0, 0, 1],
        math.radians(5.0),
        n_mu=6,
        n_phi=8,
        intensity_law=lambda mu, nu: 1.0e-8 * (0.5 + 0.5 * mu) * (nu / FREQ) ** 2,
        frequency_grid_hz=freq_grid,
    )
    tl = law_field.tensors_at(FREQ)
    assert tl.mean_intensity_J00 > 0.0
    assert tl.anisotropy_ratio > 0.0
    with pytest.raises(ValidationError):
        RadiationField.stellar_disk([0, 0, 1], math.radians(5.0), spec, n_mu=1)
    with pytest.raises(ValidationError):
        RadiationField.stellar_disk(
            [0, 0, 1], math.radians(5.0), intensity_law=lambda m, nu: m
        )


def test_direction_table_and_stokes_boundary_separation():
    spec = Spectrum.constant_occupation(1.0e-4)
    field = RadiationField.from_direction_table(
        [[1, 0, 0], [0, 1, 0]],
        spec,
        [0.1, 0.2],
        weight_type="dilution",
    )
    rt = field.tensors_at(FREQ)
    I = spec.intensity_at(FREQ)
    assert rt.mean_intensity_J00 == pytest.approx(0.3 * I, rel=1e-13)
    assert rt.component_count == 2
    with pytest.raises(ValidationError):
        RadiationField.from_direction_table(
            [[1, 0, 0]], spec, [1.2], weight_type="dilution"
        )
    with pytest.raises(ValidationError):
        RadiationField.from_direction_table([[1, 0, 0]], spec, [0.1, 0.2])
    # Transfer boundary is separately represented and validated, never pumping input.
    b = StokesBoundary(
        frequency_hz=[FREQ, FREQ * 1.001],
        stokes=np.array([[1.0, 0.1], [0.2, 0.0], [0.0, 0.0], [0.0, 0.0]]),
        provenance="synthetic boundary",
    )
    d = b.to_dict()
    assert "not used for atomic pumping" in d["purpose"]
    assert d["stokes_Q"] == [0.2, 0.0]
    with pytest.raises(ValidationError):
        StokesBoundary(frequency_hz=[FREQ], stokes=[1.0, 1.0, 1.0, 0.0])
    with pytest.raises(ValidationError):
        StokesBoundary(frequency_hz=[FREQ], stokes=[-1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValidationError):
        StokesBoundary(frequency_hz=[FREQ], stokes=[1.0, 1.0, 1.0, 0.0])
    # Isotropic background component validation.
    with pytest.raises(ValidationError):
        IsotropicBackground(spectrum="not a spectrum")
