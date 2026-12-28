"""Unit conversion, wavelength convention and constants tests."""

from __future__ import annotations

import math

import pytest

from atomic_physics_engine.constants import (
    BOHR_MAGNETON,
    PLANCK_CONSTANT,
    SPEED_OF_LIGHT,
    bohr_radius_m,
    constants_manifest,
    get_constant,
    larmor_frequency_per_tesla,
    larmor_omega_per_tesla,
)
from atomic_physics_engine.errors import UnitConversionError
from atomic_physics_engine.units import (
    air_to_vacuum_nm,
    angstrom_to_nm,
    cm_to_hz,
    cm_to_joule,
    cm_to_nm_vac,
    convert,
    einstein_A_from_f,
    f_lu_from_einstein_A,
    gauss_to_tesla,
    hz_to_cm,
    hz_to_nm_vac,
    joule_to_cm,
    nm_to_angstrom,
    nm_vac_to_cm,
    nm_vac_to_energy_j,
    nm_vac_to_hz,
    tesla_to_gauss,
    vacuum_to_air_nm,
)


def test_codata_constants_registered():
    assert get_constant("c").value == 299792458.0
    assert get_constant("h").value == 6.62607015e-34
    assert get_constant("k_B").exact is True
    assert math.isclose(
        get_constant("hbar").value, PLANCK_CONSTANT.value / (2 * math.pi), rel_tol=1e-15
    )
    assert get_constant("mu_B").unit == "J T^-1"
    with pytest.raises(KeyError):
        get_constant("not_a_constant")
    manifest = constants_manifest()
    assert "constants" in manifest and "derived" in manifest
    assert math.isclose(bohr_radius_m(), 5.29177210544e-11, rel_tol=2e-9)
    assert math.isclose(larmor_omega_per_tesla(), 8.7941000419e10, rel_tol=1e-9)
    assert math.isclose(larmor_frequency_per_tesla(), 1.3996244917e10, rel_tol=1e-9)


def test_energy_frequency_conversions_roundtrip():
    # 1 cm^-1 = h c * 100 J; 1 cm^-1 = 100 c Hz
    assert math.isclose(cm_to_joule(1.0), 1.986445857e-23, rel_tol=2e-9)
    assert math.isclose(cm_to_hz(1.0), 2.99792458e10, rel_tol=1e-12)
    for x in (0.0764255, 9231.85647501002, 159855.971776):
        assert math.isclose(joule_to_cm(cm_to_joule(x)), x, rel_tol=1e-14)
        assert math.isclose(hz_to_cm(cm_to_hz(x)), x, rel_tol=1e-14)
    # NIST rounded energies and wavelengths agree to ~1e-12 relative (rounding)
    assert cm_to_nm_vac(9231.85647501002) == pytest.approx(1083.205748169953, abs=1e-7)


def test_wavelength_frequency_energy_roundtrip():
    wl = 1083.205748169953  # NIST Ritz vacuum wavelength, nm
    hz = nm_vac_to_hz(wl)
    assert math.isclose(hz / 1e12, 276.764, rel_tol=1e-4)
    assert math.isclose(hz_to_nm_vac(hz), wl, rel_tol=1e-14)
    assert nm_vac_to_cm(wl) == pytest.approx(9231.85647501002, rel=1e-9)
    e = nm_vac_to_energy_j(wl)
    assert math.isclose(e, PLANCK_CONSTANT.value * hz, rel_tol=1e-14)
    assert cm_to_joule(9231.85647501002) == pytest.approx(e, rel=1e-9)
    assert math.isclose(nm_to_angstrom(wl), 10832.05748169953, rel_tol=1e-14)
    assert math.isclose(angstrom_to_nm(nm_to_angstrom(wl)), wl, rel_tol=1e-14)


def test_air_vacuum_edlen_convention():
    # NIST Ritz vacuum -> ExoData derived standard-air wavelengths
    pairs = [
        (1083.205748169953, 1082.9090955008473),
        (1083.3216760698845, 1083.0249919590178),
        (1083.3306453913915, 1083.0339588478796),
    ]
    for vac, air in pairs:
        calc = vacuum_to_air_nm(vac)
        assert math.isclose(calc, air, abs_tol=1e-9)
        assert calc < vac
        assert math.isclose(air_to_vacuum_nm(calc), vac, rel_tol=1e-12)
    # Below 200 nm Edlen air conversion is identity by convention
    assert vacuum_to_air_nm(150.0) == 150.0
    assert air_to_vacuum_nm(150.0) == 150.0
    with pytest.raises(ValueError):
        vacuum_to_air_nm(-1.0)
    with pytest.raises(ValueError):
        air_to_vacuum_nm(0.0)


def test_field_and_generic_conversions():
    assert math.isclose(gauss_to_tesla(1e4), 1.0, rel_tol=1e-15)
    assert math.isclose(tesla_to_gauss(1.0), 1e4, rel_tol=1e-15)
    assert convert(1.0, "cm^-1", "Hz") == pytest.approx(cm_to_hz(1.0))
    assert convert(1.0, "GHz", "MHz") == pytest.approx(1000.0)
    assert convert(1.0, "T", "G") == pytest.approx(1e4)
    assert convert(500.0, "nm", "m") == pytest.approx(5e-7)
    with pytest.raises(UnitConversionError):
        convert(1.0, "K", "J")
    with pytest.raises(UnitConversionError):
        convert(1.0, "nm_air", "nm")


def test_einstein_A_f_relation_matches_nist_rounded_values():
    # NIST values (registered data, not fabricated)
    vals = [
        (0.059902, 1083.205748169953, 3.0, 1.0, 1.0216e7),
        (0.17974, 1083.3216760698845, 3.0, 3.0, 1.0216e7),
        (0.29958, 1083.3306453913915, 3.0, 5.0, 1.0216e7),
    ]
    for f, wl, gl, gu, A in vals:
        calc = einstein_A_from_f(f, wl, gl, gu)
        assert abs(calc - A) / A < 1e-3
        assert f_lu_from_einstein_A(A, wl, gl, gu) == pytest.approx(f, rel=1e-3)
    assert math.isclose(SPEED_OF_LIGHT.value, 299792458.0)
    assert math.isclose(BOHR_MAGNETON.value, 9.2740100657e-24)
