"""Explicit unit conversions and wavelength conventions.

Internal physics conventions:
- energies may be carried in cm^-1 or J with explicit unit labels;
- vacuum wavelength/frequency is authoritative for photon energy;
- air wavelengths are I/O representation only, converted with the Edlen
  (1966) standard-air dispersion formula (same convention as ExoData's
  `exodata.matching.airvac` module, independently reimplemented here);
- magnetic fields are SI tesla internally, with explicit gauss conversion.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .constants import (
    BOHR_MAGNETON,
    ELEMENTARY_CHARGE,
    ELECTRON_MASS,
    PLANCK_CONSTANT,
    REDUCED_PLANCK_CONSTANT,
    SPEED_OF_LIGHT,
    VACUUM_PERMITTIVITY,
)
from .errors import UnitConversionError

# Edlen (1966) dispersion formula for standard air, sigma in inverse micrometres.
_EDLEN_A = 8342.54
_EDLEN_B = 2406147.0
_EDLEN_C = 130.0
_EDLEN_D = 15998.0
_EDLEN_E = 38.9
_MIN_AIR_NM = 200.0

CM1_TO_J = 100.0 * PLANCK_CONSTANT.value * SPEED_OF_LIGHT.value
CM1_TO_HZ = 100.0 * SPEED_OF_LIGHT.value


def cm_to_joule(value: float | np.ndarray) -> float | np.ndarray:
    """Convert wavenumber in cm^-1 to energy in joule."""
    arr = np.asarray(value, dtype=np.float64)
    out = arr * CM1_TO_J
    return float(out) if np.ndim(value) == 0 else out


def joule_to_cm(value: float | np.ndarray) -> float | np.ndarray:
    """Convert energy in joule to wavenumber in cm^-1."""
    arr = np.asarray(value, dtype=np.float64)
    out = arr / CM1_TO_J
    return float(out) if np.ndim(value) == 0 else out


def cm_to_hz(value: float | np.ndarray) -> float | np.ndarray:
    """Convert wavenumber in cm^-1 to ordinary frequency in Hz."""
    arr = np.asarray(value, dtype=np.float64)
    out = arr * CM1_TO_HZ
    return float(out) if np.ndim(value) == 0 else out


def hz_to_cm(value: float | np.ndarray) -> float | np.ndarray:
    """Convert ordinary frequency in Hz to wavenumber in cm^-1."""
    arr = np.asarray(value, dtype=np.float64)
    out = arr / CM1_TO_HZ
    return float(out) if np.ndim(value) == 0 else out


def nm_vac_to_hz(wavelength_vac_nm: float | np.ndarray) -> float | np.ndarray:
    """Convert vacuum wavelength in nm to ordinary frequency in Hz."""
    arr = np.asarray(wavelength_vac_nm, dtype=np.float64)
    if np.any(arr <= 0):
        raise ValueError("wavelength must be positive")
    out = SPEED_OF_LIGHT.value / (arr * 1e-9)
    return float(out) if np.ndim(wavelength_vac_nm) == 0 else out


def hz_to_nm_vac(frequency_hz: float | np.ndarray) -> float | np.ndarray:
    """Convert ordinary frequency in Hz to vacuum wavelength in nm."""
    arr = np.asarray(frequency_hz, dtype=np.float64)
    if np.any(arr <= 0):
        raise ValueError("frequency must be positive")
    out = SPEED_OF_LIGHT.value / arr * 1e9
    return float(out) if np.ndim(frequency_hz) == 0 else out


def nm_vac_to_energy_j(wavelength_vac_nm: float | np.ndarray) -> float | np.ndarray:
    """Convert vacuum wavelength in nm to photon energy in joule."""
    arr = np.asarray(wavelength_vac_nm, dtype=np.float64)
    if np.any(arr <= 0):
        raise ValueError("wavelength must be positive")
    out = PLANCK_CONSTANT.value * SPEED_OF_LIGHT.value / (arr * 1e-9)
    return float(out) if np.ndim(wavelength_vac_nm) == 0 else out


def nm_vac_to_cm(wavelength_vac_nm: float | np.ndarray) -> float | np.ndarray:
    """Convert vacuum wavelength in nm to wavenumber in cm^-1."""
    arr = np.asarray(wavelength_vac_nm, dtype=np.float64)
    if np.any(arr <= 0):
        raise ValueError("wavelength must be positive")
    out = 1.0e7 / arr
    return float(out) if np.ndim(wavelength_vac_nm) == 0 else out


def cm_to_nm_vac(wavenumber_cm: float | np.ndarray) -> float | np.ndarray:
    """Convert wavenumber in cm^-1 to vacuum wavelength in nm."""
    arr = np.asarray(wavenumber_cm, dtype=np.float64)
    if np.any(arr <= 0):
        raise ValueError("wavenumber must be positive")
    out = 1.0e7 / arr
    return float(out) if np.ndim(wavenumber_cm) == 0 else out


def nm_to_angstrom(value_nm: float | np.ndarray) -> float | np.ndarray:
    arr = np.asarray(value_nm, dtype=np.float64)
    out = arr * 10.0
    return float(out) if np.ndim(value_nm) == 0 else out


def angstrom_to_nm(value_angstrom: float | np.ndarray) -> float | np.ndarray:
    arr = np.asarray(value_angstrom, dtype=np.float64)
    out = arr / 10.0
    return float(out) if np.ndim(value_angstrom) == 0 else out


def gauss_to_tesla(value_gauss: float | np.ndarray) -> float | np.ndarray:
    arr = np.asarray(value_gauss, dtype=np.float64)
    out = arr * 1e-4
    return float(out) if np.ndim(value_gauss) == 0 else out


def tesla_to_gauss(value_tesla: float | np.ndarray) -> float | np.ndarray:
    arr = np.asarray(value_tesla, dtype=np.float64)
    out = arr * 1e4
    return float(out) if np.ndim(value_tesla) == 0 else out


def _is_scalar(x: Any) -> bool:
    return np.ndim(x) == 0


def _n_air_array(w: np.ndarray) -> np.ndarray:
    n = np.ones_like(w, dtype=np.float64)
    if np.any(w <= 0):
        raise ValueError("wavelength must be positive")
    mask = w >= _MIN_AIR_NM
    if mask.any():
        ww = w[mask]
        sigma_um = 1000.0 / ww
        s2 = sigma_um * sigma_um
        n[mask] = (
            1.0
            + (_EDLEN_A + _EDLEN_B / (_EDLEN_C - s2) + _EDLEN_D / (_EDLEN_E - s2))
            * 1e-8
        )
    return n


def n_air(wavelength_nm: float | np.ndarray) -> float | np.ndarray:
    """Refractive index of standard air (1.0 below 200 nm)."""
    w = np.asarray(wavelength_nm, dtype=np.float64)
    n = _n_air_array(w)
    return float(n) if _is_scalar(wavelength_nm) else n


def air_to_vacuum_nm(wavelength_air_nm: float | np.ndarray) -> float | np.ndarray:
    """Convert standard-air wavelength in nm to vacuum wavelength in nm."""
    w = np.asarray(wavelength_air_nm, dtype=np.float64)
    out = w * _n_air_array(w)
    return float(out) if _is_scalar(wavelength_air_nm) else out


def vacuum_to_air_nm(wavelength_vac_nm: float | np.ndarray) -> float | np.ndarray:
    """Convert vacuum wavelength in nm to standard-air wavelength in nm."""
    w0 = np.asarray(wavelength_vac_nm, dtype=np.float64)
    if np.any(w0 <= 0):
        raise ValueError("wavelength must be positive")
    out = w0.copy()
    mask = w0 >= _MIN_AIR_NM
    if mask.any():
        w = w0[mask].copy()
        for _ in range(3):
            w = w0[mask] / _n_air_array(w)
        out[mask] = w
    return float(out) if _is_scalar(wavelength_vac_nm) else out


def air_to_vacuum_angstrom(
    wavelength_angstrom: float | np.ndarray,
) -> float | np.ndarray:
    return (
        air_to_vacuum_nm(np.asarray(wavelength_angstrom, dtype=np.float64) / 10.0)
        * 10.0
    )


def vacuum_to_air_angstrom(
    wavelength_angstrom: float | np.ndarray,
) -> float | np.ndarray:
    return (
        vacuum_to_air_nm(np.asarray(wavelength_angstrom, dtype=np.float64) / 10.0)
        * 10.0
    )


def larmor_omega_rad_s(field_tesla: float | np.ndarray) -> float | np.ndarray:
    """Larmor angular frequency mu_B B / hbar (rad s^-1)."""
    arr = np.asarray(field_tesla, dtype=np.float64)
    out = arr * (BOHR_MAGNETON.value / REDUCED_PLANCK_CONSTANT.value)
    return float(out) if np.ndim(field_tesla) == 0 else out


def einstein_A_from_f(
    f_lu: float,
    wavelength_vac_nm: float,
    g_lower: float,
    g_upper: float,
) -> float:
    """Compute A_ul from absorption f_lu using EQ-022 (SI, lambda in m)."""
    lam_m = wavelength_vac_nm * 1e-9
    e = ELEMENTARY_CHARGE.value
    me = ELECTRON_MASS.value
    eps0 = VACUUM_PERMITTIVITY.value
    c = SPEED_OF_LIGHT.value
    return (
        (2.0 * math.pi * e * e)
        / (eps0 * me * c)
        * (g_lower / g_upper)
        * f_lu
        / (lam_m * lam_m)
    )


def f_lu_from_einstein_A(
    A_ul: float,
    wavelength_vac_nm: float,
    g_lower: float,
    g_upper: float,
) -> float:
    """Inverse of EQ-022: absorption f_lu from A_ul (vacuum wavelength)."""
    lam_m = wavelength_vac_nm * 1e-9
    e = ELEMENTARY_CHARGE.value
    me = ELECTRON_MASS.value
    eps0 = VACUUM_PERMITTIVITY.value
    c = SPEED_OF_LIGHT.value
    return (
        A_ul
        * (eps0 * me * c)
        / (2.0 * math.pi * e * e)
        * (g_upper / g_lower)
        * (lam_m * lam_m)
    )


def einstein_B_from_A(A_ul: float, frequency_hz: float) -> float:
    """Derived Einstein B_ul coefficient (SI, per-Hz energy density convention).

    B_ul = A_ul c^3 / (8 pi h nu^3), units m^3 J^-1 s^-2.
    """
    c = SPEED_OF_LIGHT.value
    h = PLANCK_CONSTANT.value
    if frequency_hz <= 0:
        raise ValueError("frequency must be positive")
    return A_ul * c**3 / (8.0 * math.pi * h * frequency_hz**3)


def convert(
    value: float | np.ndarray, from_unit: str, to_unit: str
) -> float | np.ndarray:
    """Convert between registered explicit units without implicit conversions.

    Supported exact identities: length (nm, angstrom, m), energy/frequency
    (cm^-1, J, Hz, MHz, GHz), field (T, G), time/frequency (s, s^-1).
    Wavelength air/vacuum conversions require the dedicated functions.
    """
    if from_unit == to_unit:
        return value
    arr = np.asarray(value, dtype=np.float64)
    length_to_m = {"nm": 1e-9, "angstrom": 1e-10, "m": 1.0}
    energy_to_j = {"J": 1.0}
    if from_unit in length_to_m and to_unit in length_to_m:
        out = arr * length_to_m[from_unit] / length_to_m[to_unit]
    elif from_unit == "cm^-1" and to_unit == "J":
        out = arr * CM1_TO_J
    elif from_unit == "J" and to_unit == "cm^-1":
        out = arr / CM1_TO_J
    elif from_unit == "cm^-1" and to_unit == "Hz":
        out = arr * CM1_TO_HZ
    elif from_unit == "Hz" and to_unit == "cm^-1":
        out = arr / CM1_TO_HZ
    elif from_unit in {"MHz", "GHz", "Hz"} and to_unit in {"MHz", "GHz", "Hz"}:
        scale = {"Hz": 1.0, "MHz": 1e6, "GHz": 1e9}
        out = arr * scale[from_unit] / scale[to_unit]
    elif from_unit == "nm" and to_unit == "Hz":
        out = nm_vac_to_hz(arr)
    elif from_unit == "Hz" and to_unit == "nm":
        out = hz_to_nm_vac(arr)
    elif from_unit in {"T", "G"} and to_unit in {"T", "G"}:
        out = (
            arr
            * (1e-4 if from_unit == "G" else 1.0)
            / (1e-4 if to_unit == "G" else 1.0)
        )
    elif from_unit == "s" and to_unit == "Hz":
        out = 1.0 / arr
    elif from_unit == "Hz" and to_unit == "s":
        out = 1.0 / arr
    else:
        raise UnitConversionError(
            f"Unsupported unit conversion: {from_unit!r} -> {to_unit!r}; "
            "air/vacuum wavelength conversion requires dedicated functions"
        )
    return float(out) if np.ndim(value) == 0 else out
