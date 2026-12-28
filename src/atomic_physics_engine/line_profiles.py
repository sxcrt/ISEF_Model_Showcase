"""Physically parameterized spectral line profiles for polarized-synthesis stage.

Profiles are normalized in ordinary frequency (Hz)::

    integral_{-inf}^{inf} Re[phi(nu)] dnu = 1

Two profile families are supported:

* ``voigt``: complex Faddeeva/Voigt profile w(x + i a) / (sqrt(pi) Delta_nu_D).
  Its real part is the absorptive Voigt profile and its imaginary part is the
  corresponding dispersion (Hilbert-transform) profile used for
  magneto-optical coefficients.  The damping parameter is
  a = gamma_L / Delta_nu_D, where gamma_L is the Lorentzian HWHM in Hz.
* ``doppler``: purely real Gaussian exp(-x^2)/(sqrt(pi) Delta_nu_D), with no
  dispersion term.

Doppler width convention: ``x = (nu - nu_center)/Delta_nu_D`` and
``Delta_nu_D = nu_rest * v_D / c``, where ``v_D`` is the Gaussian 1/e velocity
width parameter (sqrt(2 k_B T / m) for thermal broadening plus optional
microturbulent velocity in quadrature).  This is the same Gaussian width
convention used by Oklopcic et al. (2020) / HAZEL's ``deltav`` parameter.

Natural broadening: for an upper coherence with total spontaneous population
decay rate Gamma_u (s^-1) and lower decay rate Gamma_l, the optical coherence
HWHM in frequency is gamma_L = (Gamma_u + Gamma_l)/(4 pi) Hz (natural FWHM =
(Gamma_u+Gamma_l)/(2 pi)).  For a coherence pair of two upper field-dressed
states the caller supplies the mean upper decay rate.

Other broadening: only explicit ``extra_lorentz_hwhm_hz`` (or the physical
``temperature_K`` + ``atomic_mass_kg`` + ``microturbulent_velocity_m_s``
parameters) is accepted.  There is no hidden damping default.  Bulk velocity
is an explicit line-of-sight velocity; default convention is positive receding
(redshift) with non-relativistic Doppler shift nu = nu_rest/(1+beta); an
explicit relativistic switch is available.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy.special import wofz

from .constants import BOLTZMANN_CONSTANT, SPEED_OF_LIGHT
from .errors import ValidationError


def _finite_positive(value: Any, name: str) -> float:
    v = float(value)
    if not math.isfinite(v) or v <= 0.0:
        raise ValidationError(f"{name} must be finite and > 0")
    return v


def _finite_nonnegative(value: Any, name: str) -> float:
    v = float(value)
    if not math.isfinite(v) or v < 0.0:
        raise ValidationError(f"{name} must be finite and >= 0")
    return v


@dataclass(frozen=True)
class LineProfileSpec:
    """Explicit physical line-profile configuration."""

    profile_type: str = "voigt"
    doppler_width_velocity_m_s: float | None = None
    temperature_K: float | None = None
    atomic_mass_kg: float | None = None
    microturbulent_velocity_m_s: float = 0.0
    bulk_velocity_m_s: float = 0.0
    include_natural_broadening: bool = True
    lower_natural_rate_s_inv: float = 0.0
    extra_lorentz_hwhm_hz: float = 0.0
    relativistic_doppler: bool = False

    def __post_init__(self):
        if self.profile_type not in {"voigt", "doppler"}:
            raise ValidationError("profile_type must be 'voigt' or 'doppler'")
        if not isinstance(self.include_natural_broadening, bool):
            raise ValidationError("include_natural_broadening must be bool")
        if not isinstance(self.relativistic_doppler, bool):
            raise ValidationError("relativistic_doppler must be bool")
        object.__setattr__(
            self,
            "microturbulent_velocity_m_s",
            _finite_nonnegative(
                self.microturbulent_velocity_m_s, "microturbulent_velocity_m_s"
            ),
        )
        object.__setattr__(
            self,
            "bulk_velocity_m_s",
            float(self.bulk_velocity_m_s),
        )
        if not math.isfinite(self.bulk_velocity_m_s):
            raise ValidationError("bulk_velocity_m_s must be finite")
        beta = abs(self.bulk_velocity_m_s) / SPEED_OF_LIGHT.value
        if beta >= 1.0:
            raise ValidationError("bulk_velocity_m_s must be subluminal")
        object.__setattr__(
            self,
            "lower_natural_rate_s_inv",
            _finite_nonnegative(
                self.lower_natural_rate_s_inv, "lower_natural_rate_s_inv"
            ),
        )
        object.__setattr__(
            self,
            "extra_lorentz_hwhm_hz",
            _finite_nonnegative(self.extra_lorentz_hwhm_hz, "extra_lorentz_hwhm_hz"),
        )
        has_v = self.doppler_width_velocity_m_s is not None
        has_tm = self.temperature_K is not None or self.atomic_mass_kg is not None
        if has_v and has_tm:
            raise ValidationError(
                "specify either doppler_width_velocity_m_s or temperature_K+atomic_mass_kg, not both"
            )
        if has_v:
            v = _finite_positive(
                self.doppler_width_velocity_m_s, "doppler_width_velocity_m_s"
            )
            if self.microturbulent_velocity_m_s != 0.0:
                raise ValidationError(
                    "when doppler_width_velocity_m_s is supplied directly, "
                    "microturbulent_velocity_m_s must be 0 (combine explicitly beforehand)"
                )
            if v >= SPEED_OF_LIGHT.value:
                raise ValidationError("doppler width velocity must be subluminal")
            object.__setattr__(self, "doppler_width_velocity_m_s", v)
        elif has_tm:
            if self.temperature_K is None or self.atomic_mass_kg is None:
                raise ValidationError(
                    "temperature_K and atomic_mass_kg must both be supplied to derive thermal Doppler width"
                )
            T = _finite_positive(self.temperature_K, "temperature_K")
            m = _finite_positive(self.atomic_mass_kg, "atomic_mass_kg")
            object.__setattr__(self, "temperature_K", T)
            object.__setattr__(self, "atomic_mass_kg", m)
            v_th = math.sqrt(2.0 * BOLTZMANN_CONSTANT.value * T / m)
            v_tot = math.hypot(v_th, self.microturbulent_velocity_m_s)
            object.__setattr__(self, "doppler_width_velocity_m_s", float(v_tot))
        else:
            raise ValidationError(
                "LineProfileSpec requires doppler_width_velocity_m_s or "
                "temperature_K + atomic_mass_kg (no hidden Doppler width default)"
            )

    @property
    def doppler_velocity_m_s(self) -> float:
        return float(self.doppler_width_velocity_m_s)  # type: ignore[arg-type]

    def shifted_center_frequency_hz(self, rest_frequency_hz: float) -> float:
        nu0 = _finite_positive(rest_frequency_hz, "rest_frequency_hz")
        beta = self.bulk_velocity_m_s / SPEED_OF_LIGHT.value
        if self.relativistic_doppler:
            factor = math.sqrt((1.0 - beta) / (1.0 + beta))
            return float(nu0 * factor)
        # Non-relativistic Doppler; positive velocity receding -> redshift.
        return float(nu0 / (1.0 + beta))

    def doppler_width_hz(self, rest_frequency_hz: float) -> float:
        nu0 = _finite_positive(rest_frequency_hz, "rest_frequency_hz")
        return float(nu0 * self.doppler_velocity_m_s / SPEED_OF_LIGHT.value)

    def lorentz_hwhm_hz(
        self,
        upper_decay_rate_s_inv: float = 0.0,
    ) -> float:
        """Total Lorentzian HWHM in Hz (natural + explicit extra)."""
        upper = _finite_nonnegative(upper_decay_rate_s_inv, "upper_decay_rate_s_inv")
        natural = 0.0
        if self.include_natural_broadening:
            natural = (upper + self.lower_natural_rate_s_inv) / (4.0 * math.pi)
        return float(natural + self.extra_lorentz_hwhm_hz)

    def profile_values(
        self,
        frequency_hz: np.ndarray,
        rest_frequency_hz: float,
        *,
        upper_decay_rate_s_inv: float = 0.0,
        lower_decay_rate_s_inv: float | None = None,
    ) -> np.ndarray:
        """Complex normalized profile evaluated at frequency_hz."""
        nu = np.atleast_1d(np.asarray(frequency_hz, dtype=float))
        if nu.ndim != 1 or nu.size == 0 or not np.all(np.isfinite(nu)):
            raise ValidationError("frequency grid must be finite 1-D non-empty")
        nu0 = _finite_positive(rest_frequency_hz, "rest_frequency_hz")
        nu_center = self.shifted_center_frequency_hz(nu0)
        dnu_D = self.doppler_width_hz(nu0)
        x = (nu - nu_center) / dnu_D
        if self.profile_type == "doppler":
            real = np.exp(-(x * x)) / (math.sqrt(math.pi) * dnu_D)
            return real.astype(complex)
        upper = float(upper_decay_rate_s_inv)
        gamma_l = self.lorentz_hwhm_hz(upper)
        if lower_decay_rate_s_inv is not None:
            lower_rate = _finite_nonnegative(
                lower_decay_rate_s_inv, "lower_decay_rate_s_inv"
            )
            natural = (
                (upper + lower_rate) / (4.0 * math.pi)
                if self.include_natural_broadening
                else 0.0
            )
            gamma_l = natural + self.extra_lorentz_hwhm_hz
        a = gamma_l / dnu_D
        w = wofz(x + 1j * a)
        return (w / (math.sqrt(math.pi) * dnu_D)).astype(complex)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_type": self.profile_type,
            "doppler_width_velocity_m_s": self.doppler_width_velocity_m_s,
            "doppler_width_velocity_definition": (
                "Gaussian 1/e velocity width parameter Delta_v; "
                "Delta_nu_D = nu_rest*Delta_v/c; profile exp(-((nu-nu_c)/Delta_nu_D)^2)"
            ),
            "temperature_K": self.temperature_K,
            "atomic_mass_kg": self.atomic_mass_kg,
            "microturbulent_velocity_m_s": self.microturbulent_velocity_m_s,
            "doppler_width_from_thermal_plus_microturbulent": (
                self.temperature_K is not None
            ),
            "bulk_velocity_m_s": self.bulk_velocity_m_s,
            "bulk_velocity_convention": (
                "positive receding (redshift); "
                + (
                    "special-relativistic Doppler factor"
                    if self.relativistic_doppler
                    else "non-relativistic nu=nu_rest/(1+beta)"
                )
            ),
            "relativistic_doppler": self.relativistic_doppler,
            "include_natural_broadening": self.include_natural_broadening,
            "natural_broadening_definition": (
                "Lorentz HWHM gamma_L=(Gamma_u+Gamma_l)/(4*pi) for optical coherence decay rates in s^-1"
            ),
            "lower_natural_rate_s_inv": self.lower_natural_rate_s_inv,
            "extra_lorentz_hwhm_hz": self.extra_lorentz_hwhm_hz,
            "extra_lorentz_note": (
                "Explicit added Lorentz HWHM in Hz; zero by default; must be tied to a "
                "stated physical mechanism/provenance when nonzero."
            ),
            "normalization": "integral Re[profile(nu)] dnu = 1 in Hz",
        }
