"""CODATA 2022 constants used by the atomic data layer.

Values are copied from the verified scientific requirements registry
(`scientific_requirements_specification.json`, REQ-CONST-001..008), sourced from
https://physics.nist.gov/cuu/Constants/. No constants are invented here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Constant:
    symbol: str
    name: str
    value: float
    unit: str
    uncertainty: float | None
    uncertainty_unit: str | None
    exact: bool
    source: str
    url: str

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "uncertainty": self.uncertainty,
            "uncertainty_unit": self.uncertainty_unit,
            "exact": self.exact,
            "source": self.source,
            "url": self.url,
        }


_CODATA_URL = "https://physics.nist.gov/cuu/Constants/"
_CODATA_SOURCE = "CODATA 2022 (NIST); scientific requirements registry REQ-CONST-001..008"

SPEED_OF_LIGHT = Constant(
    "c",
    "Speed of light in vacuum",
    299792458.0,
    "m s^-1",
    None,
    None,
    True,
    _CODATA_SOURCE,
    _CODATA_URL,
)
PLANCK_CONSTANT = Constant(
    "h",
    "Planck constant",
    6.62607015e-34,
    "J s",
    None,
    None,
    True,
    _CODATA_SOURCE,
    _CODATA_URL,
)
REDUCED_PLANCK_CONSTANT = Constant(
    "hbar",
    "Reduced Planck constant",
    PLANCK_CONSTANT.value / (2.0 * math.pi),
    "J s",
    None,
    None,
    True,
    _CODATA_SOURCE + " (exact from h/(2*pi))",
    _CODATA_URL,
)
BOLTZMANN_CONSTANT = Constant(
    "k_B",
    "Boltzmann constant",
    1.380649e-23,
    "J K^-1",
    None,
    None,
    True,
    _CODATA_SOURCE,
    _CODATA_URL,
)
BOHR_MAGNETON = Constant(
    "mu_B",
    "Bohr magneton",
    9.2740100657e-24,
    "J T^-1",
    2.9e-33,
    "J T^-1",
    False,
    _CODATA_SOURCE + "; value 9.2740100657(29)e-24",
    _CODATA_URL,
)
ELEMENTARY_CHARGE = Constant(
    "e",
    "Elementary charge",
    1.602176634e-19,
    "C",
    None,
    None,
    True,
    _CODATA_SOURCE,
    _CODATA_URL,
)
ELECTRON_MASS = Constant(
    "m_e",
    "Electron mass",
    9.1093837139e-31,
    "kg",
    2.8e-40,
    "kg",
    False,
    _CODATA_SOURCE + "; value 9.1093837139(28)e-31",
    _CODATA_URL,
)
VACUUM_PERMITTIVITY = Constant(
    "epsilon_0",
    "Vacuum electric permittivity",
    8.8541878188e-12,
    "F m^-1",
    1.4e-21,
    "F m^-1",
    False,
    _CODATA_SOURCE + "; value 8.8541878188(14)e-12",
    _CODATA_URL,
)

CONSTANTS: dict[str, Constant] = {
    c.symbol: c
    for c in (
        SPEED_OF_LIGHT,
        PLANCK_CONSTANT,
        REDUCED_PLANCK_CONSTANT,
        BOLTZMANN_CONSTANT,
        BOHR_MAGNETON,
        ELEMENTARY_CHARGE,
        ELECTRON_MASS,
        VACUUM_PERMITTIVITY,
    )
}


def get_constant(symbol: str) -> Constant:
    """Return a CODATA 2022 constant by symbol or raise KeyError."""
    if symbol not in CONSTANTS:
        raise KeyError(f"Unknown constant symbol: {symbol!r}")
    return CONSTANTS[symbol]


def bohr_radius_m() -> float:
    """Bohr radius in metres derived from the registered SI constants."""
    hbar = REDUCED_PLANCK_CONSTANT.value
    eps0 = VACUUM_PERMITTIVITY.value
    me = ELECTRON_MASS.value
    e = ELEMENTARY_CHARGE.value
    return 4.0 * math.pi * eps0 * hbar**2 / (me * e**2)


def larmor_omega_per_tesla() -> float:
    """Larmor angular frequency per tesla, mu_B/hbar (rad s^-1 T^-1)."""
    return BOHR_MAGNETON.value / REDUCED_PLANCK_CONSTANT.value


def larmor_frequency_per_tesla() -> float:
    """Ordinary Larmor frequency per tesla, mu_B/h (Hz T^-1)."""
    return BOHR_MAGNETON.value / PLANCK_CONSTANT.value


def constants_manifest() -> dict:
    """Machine-readable manifest of the CODATA constants used."""
    return {
        "source": _CODATA_SOURCE,
        "url": _CODATA_URL,
        "constants": {k: v.to_dict() for k, v in CONSTANTS.items()},
        "derived": {
            "bohr_radius_m": bohr_radius_m(),
            "larmor_omega_rad_s_T": larmor_omega_per_tesla(),
            "larmor_frequency_Hz_T": larmor_frequency_per_tesla(),
        },
    }
