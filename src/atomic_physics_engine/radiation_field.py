"""Configurable unpolarized radiation field and its irreducible tensors.

This module implements scientific requirements equations EQ-024--EQ-029 in SI units:

* specific intensity I_nu(nu, n_hat) in W m^-2 Hz^-1 sr^-1;
* scalar angular tensors T^K_Q(n_hat) (EQ-026);
* radiation-field moments J^K_Q(nu) and dimensionless occupation tensors
  n^K_Q(nu) = c^2 / (2 h nu^3) J^K_Q(nu) (EQ-024/025);
* field coherency tensor C_ij(nu) = integral dOmega I_nu (delta_ij - n_i n_j)
  for unpolarized radiation, used by the dipole-absorption superoperator.

Input radiation is kept strictly separate from radiation emitted by the atom
(the latter belongs to the atomic/RT layers) and from a transfer boundary
Stokes vector (`StokesBoundary`, which is never used for atomic pumping).

Baseline radiation is unpolarized.  No solar/Allen default is assumed; all
presets require an explicit spectrum, direction and angular size.  No negative
intensity or silent frequency extrapolation is allowed.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from .constants import (
    BOLTZMANN_CONSTANT,
    PLANCK_CONSTANT,
    SPEED_OF_LIGHT,
)
from .coordinates import (
    Frame,
    angular_tensor_function,
    normalize_vector,
    rotate_spherical_tensor,
    tensor_rotation_matrix,
)
from .errors import ValidationError


# ---------------------------------------------------------------------------
# Spectrum
# ---------------------------------------------------------------------------


def _finite_positive_array(values: Any, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValidationError(f"{name} must be a one-dimensional array")
    if arr.size == 0:
        raise ValidationError(f"{name} must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValidationError(f"{name} must be finite")
    if np.any(arr <= 0.0):
        raise ValidationError(f"{name} must be strictly positive")
    if arr.size > 1 and np.any(np.diff(arr) <= 0.0):
        raise ValidationError(f"{name} must be strictly increasing")
    return arr


def planck_specific_intensity(
    frequency_hz: Any, temperature_K: float
) -> np.ndarray | float:
    """Blackbody specific intensity B_nu(T) [W m^-2 Hz^-1 sr^-1]."""
    T = float(temperature_K)
    if not math.isfinite(T) or T <= 0.0:
        raise ValidationError("temperature_K must be finite and > 0")
    nu = np.asarray(frequency_hz, dtype=float)
    if np.any(~np.isfinite(nu)) or np.any(nu <= 0.0):
        raise ValidationError("frequency_hz must be finite and > 0")
    c = SPEED_OF_LIGHT.value
    h = PLANCK_CONSTANT.value
    k = BOLTZMANN_CONSTANT.value
    x = h * nu / (k * T)
    # Avoid overflow in exp for very large x; radiation is effectively zero.
    safe = np.minimum(x, 700.0)
    denom = np.expm1(safe)
    out = 2.0 * h * nu**3 / (c * c) / denom
    out = np.where(x > 700.0, 0.0, out)
    return float(out) if np.ndim(frequency_hz) == 0 else out


def occupation_from_intensity(frequency_hz: Any, intensity: Any) -> np.ndarray | float:
    """Convert specific intensity to occupation n = c^2 I_nu / (2 h nu^3)."""
    nu = np.asarray(frequency_hz, dtype=float)
    I = np.asarray(intensity, dtype=float)
    if np.any(~np.isfinite(nu)) or np.any(nu <= 0.0):
        raise ValidationError("frequency_hz must be finite and > 0")
    if np.any(~np.isfinite(I)) or np.any(I < 0.0):
        raise ValidationError("intensity must be finite and non-negative")
    c = SPEED_OF_LIGHT.value
    h = PLANCK_CONSTANT.value
    out = c * c * I / (2.0 * h * nu**3)
    return (
        float(out) if (np.ndim(frequency_hz) == 0 and np.ndim(intensity) == 0) else out
    )


def intensity_from_occupation(frequency_hz: Any, occupation: Any) -> np.ndarray | float:
    """Inverse of occupation_from_intensity (EQ-025)."""
    nu = np.asarray(frequency_hz, dtype=float)
    n = np.asarray(occupation, dtype=float)
    if np.any(~np.isfinite(nu)) or np.any(nu <= 0.0):
        raise ValidationError("frequency_hz must be finite and > 0")
    if np.any(~np.isfinite(n)) or np.any(n < 0.0):
        raise ValidationError("occupation must be finite and non-negative")
    c = SPEED_OF_LIGHT.value
    h = PLANCK_CONSTANT.value
    out = 2.0 * h * nu**3 * n / (c * c)
    return (
        float(out) if (np.ndim(frequency_hz) == 0 and np.ndim(occupation) == 0) else out
    )


@dataclass(frozen=True)
class Spectrum:
    """Frequency-dependent specific intensity (or analytic spectrum).

    Supported kinds:
    - ``tabulated``: linear interpolation in frequency of ``intensity``
      [W m^-2 Hz^-1 sr^-1].  Querying outside the supplied grid raises
      ``ValidationError`` (no silent extrapolation).
    - ``blackbody``: ``dilution * scale * B_nu(T)``.
    - ``constant_intensity``: ``scale * value`` [W m^-2 Hz^-1 sr^-1].
    - ``constant_occupation``: ``scale * value`` in photon occupation units,
      converted to intensity with EQ-025.

    ``scale`` is an explicit non-negative multiplier used e.g. for limb
    darkening.  All arrays are copied and made read-only.
    """

    kind: str = "tabulated"
    frequency_hz: np.ndarray | None = None
    intensity: np.ndarray | None = None
    temperature_K: float | None = None
    value: float | None = None
    dilution: float = 1.0
    scale: float = 1.0
    provenance: str = "user supplied"

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str):
            raise ValidationError("Spectrum.kind must be a string")
        if not math.isfinite(float(self.scale)) or float(self.scale) < 0.0:
            raise ValidationError("Spectrum.scale must be finite and >= 0")
        if not math.isfinite(float(self.dilution)) or float(self.dilution) < 0.0:
            raise ValidationError("Spectrum.dilution must be finite and >= 0")
        if self.kind == "tabulated":
            if self.frequency_hz is None or self.intensity is None:
                raise ValidationError(
                    "tabulated Spectrum requires frequency_hz and intensity"
                )
            nu = _finite_positive_array(self.frequency_hz, "frequency_hz")
            vals = np.asarray(self.intensity, dtype=float)
            if vals.ndim != 1 or vals.shape != nu.shape:
                raise ValidationError(
                    "spectrum intensity must be a 1-D array with the same shape as frequency_hz"
                )
            if not np.all(np.isfinite(vals)) or np.any(vals < 0.0):
                raise ValidationError(
                    "spectrum intensity must be finite and non-negative"
                )
            nu = nu.copy()
            vals = vals.copy()
            nu.setflags(write=False)
            vals.setflags(write=False)
            object.__setattr__(self, "frequency_hz", nu)
            object.__setattr__(self, "intensity", vals)
        elif self.kind == "blackbody":
            if self.temperature_K is None:
                raise ValidationError("blackbody Spectrum requires temperature_K")
            T = float(self.temperature_K)
            if not math.isfinite(T) or T <= 0.0:
                raise ValidationError("temperature_K must be finite and > 0")
            object.__setattr__(self, "temperature_K", T)
            object.__setattr__(self, "frequency_hz", None)
            object.__setattr__(self, "intensity", None)
        elif self.kind in {"constant_intensity", "constant_occupation"}:
            if self.value is None:
                raise ValidationError(f"{self.kind} Spectrum requires value")
            v = float(self.value)
            if not math.isfinite(v) or v < 0.0:
                raise ValidationError("constant Spectrum value must be finite and >= 0")
            object.__setattr__(self, "value", v)
            object.__setattr__(self, "frequency_hz", None)
            object.__setattr__(self, "intensity", None)
        else:
            raise ValidationError(
                "Spectrum.kind must be one of tabulated, blackbody, "
                "constant_intensity, constant_occupation"
            )

    # ----------------------------------------------------------- constructors
    @classmethod
    def from_intensity(
        cls,
        frequency_hz: Any,
        intensity: Any,
        *,
        provenance: str = "user supplied tabulated specific intensity",
    ) -> "Spectrum":
        return cls(
            kind="tabulated",
            frequency_hz=frequency_hz,
            intensity=intensity,
            provenance=provenance,
        )

    @classmethod
    def from_occupation(
        cls,
        frequency_hz: Any,
        occupation: Any,
        *,
        provenance: str = "user supplied occupation converted with EQ-025",
    ) -> "Spectrum":
        nu = _finite_positive_array(frequency_hz, "frequency_hz")
        occ = np.asarray(occupation, dtype=float)
        if occ.ndim != 1 or occ.shape != nu.shape:
            raise ValidationError(
                "occupation must be a 1-D array with the same shape as frequency_hz"
            )
        if not np.all(np.isfinite(occ)) or np.any(occ < 0.0):
            raise ValidationError("occupation must be finite and non-negative")
        I = np.asarray(intensity_from_occupation(nu, occ), dtype=float)
        return cls.from_intensity(nu, I, provenance=provenance)

    @classmethod
    def blackbody(
        cls,
        temperature_K: float,
        *,
        dilution: float = 1.0,
        provenance: str | None = None,
    ) -> "Spectrum":
        return cls(
            kind="blackbody",
            temperature_K=float(temperature_K),
            dilution=float(dilution),
            provenance=provenance
            or f"Planck blackbody T={float(temperature_K):g} K, dilution={float(dilution):g}",
        )

    @classmethod
    def constant_occupation(
        cls,
        occupation: float,
        *,
        provenance: str = "synthetic constant photon occupation (not a measured SED)",
    ) -> "Spectrum":
        return cls(
            kind="constant_occupation", value=float(occupation), provenance=provenance
        )

    @classmethod
    def constant_intensity(
        cls,
        intensity: float,
        *,
        provenance: str = "synthetic constant specific intensity",
    ) -> "Spectrum":
        return cls(
            kind="constant_intensity", value=float(intensity), provenance=provenance
        )

    # -------------------------------------------------------------- operations
    def scaled(self, factor: float, *, note: str | None = None) -> "Spectrum":
        f = float(factor)
        if not math.isfinite(f) or f < 0.0:
            raise ValidationError("spectrum scale factor must be finite and >= 0")
        prov = self.provenance + (f"; {note}" if note else f"; scaled by {f:g}")
        return replace(self, scale=float(self.scale) * f, provenance=prov)

    def intensity_at(self, frequency_hz: Any) -> np.ndarray | float:
        """Evaluate specific intensity at one or more frequencies (Hz)."""
        scalar = np.ndim(frequency_hz) == 0
        nu_arr = np.atleast_1d(np.asarray(frequency_hz, dtype=float))
        if nu_arr.ndim != 1 or nu_arr.size == 0:
            raise ValidationError(
                "frequency query must be a non-empty scalar/1-D array"
            )
        if not np.all(np.isfinite(nu_arr)) or np.any(nu_arr <= 0.0):
            raise ValidationError("frequency query must be finite and > 0")
        if self.kind == "tabulated":
            nu = self.frequency_hz
            vals = self.intensity
            assert nu is not None and vals is not None
            if nu.size == 1:
                tol = max(1e-9 * float(nu[0]), 1e-6)
                if np.any(np.abs(nu_arr - nu[0]) > tol):
                    raise ValidationError(
                        f"single-point tabulated spectrum at {nu[0]:.6e} Hz cannot be "
                        f"evaluated at {nu_arr.tolist()} Hz without extrapolation"
                    )
                out = np.full(nu_arr.shape, float(vals[0]), dtype=float)
            else:
                if np.any(nu_arr < nu[0] * (1.0 - 1e-12)) or np.any(
                    nu_arr > nu[-1] * (1.0 + 1e-12)
                ):
                    raise ValidationError(
                        f"frequency query [{nu_arr.min():.6e}, {nu_arr.max():.6e}] Hz "
                        f"outside tabulated spectrum range [{nu[0]:.6e}, {nu[-1]:.6e}] Hz; "
                        "explicit extrapolation is not allowed"
                    )
                out = np.interp(nu_arr, nu, vals)
        elif self.kind == "blackbody":
            assert self.temperature_K is not None
            out = np.asarray(
                planck_specific_intensity(nu_arr, self.temperature_K), dtype=float
            ) * float(self.dilution)
        elif self.kind == "constant_intensity":
            assert self.value is not None
            out = np.full(nu_arr.shape, float(self.value), dtype=float)
        elif self.kind == "constant_occupation":
            assert self.value is not None
            out = np.asarray(
                intensity_from_occupation(
                    nu_arr, np.full(nu_arr.shape, float(self.value))
                ),
                dtype=float,
            )
        else:  # pragma: no cover - guarded in __post_init__
            raise ValidationError(f"unsupported Spectrum.kind {self.kind!r}")
        out = out * float(self.scale)
        if not np.all(np.isfinite(out)) or np.any(out < 0.0):
            raise ValidationError(
                "spectrum evaluation produced non-finite/negative values"
            )
        return float(out[0]) if scalar else out

    def occupation_at(self, frequency_hz: Any) -> np.ndarray | float:
        scalar = np.ndim(frequency_hz) == 0
        nu_arr = np.atleast_1d(np.asarray(frequency_hz, dtype=float))
        I = np.asarray(self.intensity_at(nu_arr), dtype=float)
        out = np.asarray(occupation_from_intensity(nu_arr, I), dtype=float)
        return float(out[0]) if scalar else out

    def frequency_bounds_hz(self) -> tuple[float, float] | None:
        if self.kind == "tabulated":
            assert self.frequency_hz is not None
            return float(self.frequency_hz[0]), float(self.frequency_hz[-1])
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "frequency_hz": None
            if self.frequency_hz is None
            else [float(v) for v in self.frequency_hz],
            "intensity": None
            if self.intensity is None
            else [float(v) for v in self.intensity],
            "temperature_K": self.temperature_K,
            "value": self.value,
            "dilution": float(self.dilution),
            "scale": float(self.scale),
            "provenance": self.provenance,
        }


# ---------------------------------------------------------------------------
# Limb darkening
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LimbDarkening:
    """Normalized limb-darkening multiplier f(mu), with f(1)=1 and f>=0.

    Laws:
    - ``uniform``: f(mu)=1.
    - ``linear``: f(mu)=1 - u(1-mu).
    - ``quadratic``: f(mu)=1 - u1(1-mu) - u2(1-mu)^2.
    - ``polynomial``: f(mu)=sum_k coefficients[k] (1-mu)^k, c0=1.
    - ``callable``: arbitrary user function of mu; validated at construction
      only for f(1)=1 and non-negativity on a check grid.
    """

    law: str = "uniform"
    coefficients: tuple[float, ...] = ()
    function: Callable[[np.ndarray], np.ndarray] | None = None
    provenance: str = "user supplied limb darkening"

    def __post_init__(self) -> None:
        coeff = tuple(float(c) for c in self.coefficients)
        if not all(math.isfinite(c) for c in coeff):
            raise ValidationError("limb-darkening coefficients must be finite")
        object.__setattr__(self, "coefficients", coeff)
        if self.law == "uniform":
            if coeff:
                raise ValidationError("uniform limb darkening takes no coefficients")
        elif self.law == "linear":
            if len(coeff) != 1:
                raise ValidationError("linear limb darkening needs one coefficient u")
        elif self.law == "quadratic":
            if len(coeff) != 2:
                raise ValidationError("quadratic limb darkening needs (u1, u2)")
        elif self.law == "polynomial":
            if len(coeff) < 1 or abs(coeff[0] - 1.0) > 1e-10:
                raise ValidationError(
                    "polynomial limb darkening coefficients are in (1-mu) powers "
                    "with c0=1"
                )
        elif self.law == "callable":
            if self.function is None or not callable(self.function):
                raise ValidationError("callable limb darkening requires function(mu)")
        else:
            raise ValidationError(
                "limb-darkening law must be uniform, linear, quadratic, polynomial or callable"
            )
        # Validate positivity and normalization on a representative grid.
        mu_test = np.linspace(0.0, 1.0, 21)
        vals = np.asarray(self._evaluate_raw(mu_test), dtype=float)
        if vals.shape != mu_test.shape or not np.all(np.isfinite(vals)):
            raise ValidationError(
                "limb-darkening law returned non-finite/shape-invalid values"
            )
        if np.any(vals < -1e-12):
            raise ValidationError(
                "limb-darkening law must be non-negative on mu in [0,1]"
            )
        if abs(float(self._evaluate_raw(np.array([1.0]))[0]) - 1.0) > 1e-10:
            raise ValidationError("limb-darkening multiplier must satisfy f(mu=1)=1")

    @classmethod
    def uniform(cls) -> "LimbDarkening":
        return cls(law="uniform", provenance="uniform disk")

    @classmethod
    def linear(cls, u: float, *, provenance: str | None = None) -> "LimbDarkening":
        return cls(
            law="linear",
            coefficients=(float(u),),
            provenance=provenance or f"linear limb darkening u={float(u):g}",
        )

    @classmethod
    def quadratic(
        cls, u1: float, u2: float, *, provenance: str | None = None
    ) -> "LimbDarkening":
        return cls(
            law="quadratic",
            coefficients=(float(u1), float(u2)),
            provenance=provenance
            or f"quadratic limb darkening u1={float(u1):g}, u2={float(u2):g}",
        )

    @classmethod
    def polynomial(
        cls, coefficients: Sequence[float], *, provenance: str | None = None
    ) -> "LimbDarkening":
        return cls(
            law="polynomial",
            coefficients=tuple(float(c) for c in coefficients),
            provenance=provenance or "polynomial limb darkening in (1-mu)",
        )

    @classmethod
    def from_callable(
        cls,
        function: Callable[[np.ndarray], np.ndarray],
        *,
        provenance: str = "user supplied callable limb darkening",
    ) -> "LimbDarkening":
        return cls(law="callable", function=function, provenance=provenance)

    def _evaluate_raw(self, mu: np.ndarray) -> np.ndarray:
        mu = np.asarray(mu, dtype=float)
        x = 1.0 - mu
        if self.law == "uniform":
            return np.ones_like(mu)
        if self.law == "linear":
            return 1.0 - self.coefficients[0] * x
        if self.law == "quadratic":
            u1, u2 = self.coefficients
            return 1.0 - u1 * x - u2 * x * x
        if self.law == "polynomial":
            out = np.zeros_like(mu)
            for k, c in enumerate(self.coefficients):
                out = out + c * x**k
            return out
        if self.law == "callable":
            assert self.function is not None
            out = np.asarray(self.function(mu), dtype=float)
            return out
        raise ValidationError(
            f"unsupported limb-darkening law {self.law!r}"
        )  # pragma: no cover

    def evaluate(self, mu: Any) -> np.ndarray | float:
        scalar = np.ndim(mu) == 0
        arr = np.asarray(mu, dtype=float)
        if (
            np.any(~np.isfinite(arr))
            or np.any(arr < -1e-12)
            or np.any(arr > 1.0 + 1e-12)
        ):
            raise ValidationError("mu must lie in [0, 1]")
        arr_clipped = np.clip(arr, 0.0, 1.0)
        out = np.asarray(self._evaluate_raw(arr_clipped), dtype=float)
        if out.shape != arr.shape and out.size == 1:
            out = np.full(arr.shape, float(out.reshape(-1)[0]))
        if out.shape != arr.shape:
            raise ValidationError(
                "limb-darkening callable returned shape-incompatible values"
            )
        if not np.all(np.isfinite(out)) or np.any(out < -1e-12):
            raise ValidationError("limb-darkening evaluation is non-finite/negative")
        out = np.maximum(out, 0.0)
        return float(out) if scalar else out

    def to_dict(self) -> dict[str, Any]:
        return {
            "law": self.law,
            "coefficients": [float(c) for c in self.coefficients],
            "provenance": self.provenance,
        }


# ---------------------------------------------------------------------------
# Components and boundary condition
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DirectionalComponent:
    """Unpolarized radiation component with explicit direction and solid angle.

    ``direction`` is expressed in the containing RadiationField's frame.
    ``solid_angle_sr`` is the angular measure occupied by this component; the
    specific intensity ``spectrum`` is uniform over that angular patch (a
    collimated beam with dilution W has solid angle 4*pi*W).
    """

    direction: np.ndarray
    solid_angle_sr: float
    spectrum: Spectrum
    label: str = ""
    provenance: str = "user supplied directional component"

    def __post_init__(self) -> None:
        d = normalize_vector(self.direction, "direction")
        d = d.copy()
        d.setflags(write=False)
        object.__setattr__(self, "direction", d)
        omega = float(self.solid_angle_sr)
        if (
            not math.isfinite(omega)
            or omega <= 0.0
            or omega > 4.0 * math.pi * (1.0 + 1e-12)
        ):
            raise ValidationError("solid_angle_sr must be finite and in (0, 4*pi]")
        object.__setattr__(self, "solid_angle_sr", omega)
        if not isinstance(self.spectrum, Spectrum):
            raise ValidationError("component spectrum must be a Spectrum instance")

    @property
    def dilution(self) -> float:
        return float(self.solid_angle_sr) / (4.0 * math.pi)

    def to_dict(self) -> dict[str, Any]:
        return {
            "direction": [float(v) for v in self.direction],
            "solid_angle_sr": float(self.solid_angle_sr),
            "dilution": self.dilution,
            "spectrum": self.spectrum.to_dict(),
            "label": self.label,
            "provenance": self.provenance,
        }


@dataclass(frozen=True)
class IsotropicBackground:
    """Explicit isotropic unpolarized intensity filling the whole sphere."""

    spectrum: Spectrum
    label: str = "isotropic_background"
    provenance: str = "explicit isotropic background (never enabled silently)"

    def __post_init__(self) -> None:
        if not isinstance(self.spectrum, Spectrum):
            raise ValidationError("isotropic background spectrum must be a Spectrum")

    def to_dict(self) -> dict[str, Any]:
        return {
            "spectrum": self.spectrum.to_dict(),
            "label": self.label,
            "provenance": self.provenance,
        }


@dataclass(frozen=True)
class StokesBoundary:
    """Incident Stokes boundary for transfer — deliberately NOT pumping input.

    This object records boundary values and their convention so that a later
    radiative-transfer module can consume them without confusing them with the
    angle-integrated radiation field used in the atomic SEE.  Stokes follow
    EQ-063a (I,Q,U,V with e_x x e_y = k_hat, e^{-i omega t}).
    """

    frequency_hz: np.ndarray
    stokes: np.ndarray  # shape (4, N) or (N, 4)
    units: str = "W m^-2 Hz^-1 sr^-1"
    frame_name: str = "observer"
    propagation_direction: tuple[float, float, float] = (0.0, 0.0, 1.0)
    reference_basis: str = (
        "EQ-063a: I=|Ex|^2+|Ey|^2, Q=|Ex|^2-|Ey|^2, "
        "U=2Re(Ex Ey*), V=2Im(Ex Ey*); e_x x e_y = k_hat; exp(-i omega t)"
    )
    purpose: str = "radiative-transfer boundary only; not used for atomic pumping"
    provenance: str = "user supplied"

    def __post_init__(self) -> None:
        nu = np.asarray(self.frequency_hz, dtype=float)
        st = np.asarray(self.stokes, dtype=float)
        if nu.ndim == 0:
            nu = nu.reshape(1)
        if nu.ndim != 1 or nu.size == 0:
            raise ValidationError("boundary frequency_hz must be scalar or 1-D")
        if not np.all(np.isfinite(nu)) or np.any(nu <= 0.0):
            raise ValidationError("boundary frequencies must be finite and > 0")
        if nu.size > 1 and np.any(np.diff(nu) <= 0.0):
            raise ValidationError("boundary frequencies must be strictly increasing")
        if st.shape == (4, nu.size):
            pass
        elif st.shape == (nu.size, 4):
            st = st.T
        elif nu.size == 1 and st.shape == (4,):
            st = st.reshape(4, 1)
        else:
            raise ValidationError(
                "boundary stokes must have shape (4,N) or (N,4) matching frequency grid"
            )
        if not np.all(np.isfinite(st)):
            raise ValidationError("boundary Stokes values must be finite")
        I, Q, U, V = st
        if np.any(I < -1e-14):
            raise ValidationError("boundary Stokes I must be non-negative")
        degree_sq = Q * Q + U * U + V * V
        if np.any(degree_sq > I * I * (1.0 + 1e-9) + 1e-18):
            raise ValidationError(
                "boundary Stokes vector violates I^2 >= Q^2 + U^2 + V^2"
            )
        nu = nu.copy()
        st = st.copy()
        nu.setflags(write=False)
        st.setflags(write=False)
        object.__setattr__(self, "frequency_hz", nu)
        object.__setattr__(self, "stokes", st)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frequency_hz": [float(v) for v in self.frequency_hz],
            "stokes_I": [float(v) for v in self.stokes[0]],
            "stokes_Q": [float(v) for v in self.stokes[1]],
            "stokes_U": [float(v) for v in self.stokes[2]],
            "stokes_V": [float(v) for v in self.stokes[3]],
            "units": self.units,
            "frame_name": self.frame_name,
            "propagation_direction": [float(v) for v in self.propagation_direction],
            "reference_basis": self.reference_basis,
            "purpose": self.purpose,
            "provenance": self.provenance,
        }


# ---------------------------------------------------------------------------
# Tensor results
# ---------------------------------------------------------------------------


_Q_BASIS_DIRECTIONS = np.array(
    [
        [1.0, 0.2, 0.3],
        [-0.4, 1.0, 0.5],
        [0.2, -0.6, 1.0],
        [0.8, 0.9, -0.4],
        [-0.5, -0.7, 0.9],
        [1.0, -0.3, -0.8],
    ],
    dtype=float,
)
_Q_BASIS_DIRECTIONS = _Q_BASIS_DIRECTIONS / np.linalg.norm(
    _Q_BASIS_DIRECTIONS, axis=1, keepdims=True
)


def _cartesian_quadrupole_projection() -> np.ndarray:
    """Coefficients a^ij_Q such that n_i n_j - delta_ij/3 = sum_Q a_Q T^2_Q(n)."""
    qs = [-2, -1, 0, 1, 2]
    A = np.column_stack(
        [
            np.asarray(angular_tensor_function(2, q, _Q_BASIS_DIRECTIONS)).reshape(-1)
            for q in qs
        ]
    )
    # Use five independent components; zz = -(xx+yy).
    n = _Q_BASIS_DIRECTIONS
    comps = {
        "xx": n[:, 0] ** 2 - 1.0 / 3.0,
        "yy": n[:, 1] ** 2 - 1.0 / 3.0,
        "xy": n[:, 0] * n[:, 1],
        "xz": n[:, 0] * n[:, 2],
        "yz": n[:, 1] * n[:, 2],
    }
    coeff = np.zeros((3, 3, 5), dtype=complex)
    components_to_index = {
        "xx": (0, 0),
        "yy": (1, 1),
        "xy": (0, 1),
        "xz": (0, 2),
        "yz": (1, 2),
    }
    for name, vals in comps.items():
        a, _, _, _ = np.linalg.lstsq(A, vals.astype(complex), rcond=None)
        i, j = components_to_index[name]
        coeff[i, j, :] = a
        coeff[j, i, :] = a
        residual = np.max(np.abs(A @ a - vals))
        if residual > 1e-10:
            raise RuntimeError("failed to build T^2 quadrupole projection")
    # zz from trace zero: zz = -(xx + yy)
    coeff[2, 2, :] = -(coeff[0, 0, :] + coeff[1, 1, :])
    return coeff


_Q_PROJECTION = _cartesian_quadrupole_projection()
_QS_2 = [-2, -1, 0, 1, 2]


def cartesian_field_tensor_from_radiation_moments(
    J: dict[tuple[int, int], complex],
) -> np.ndarray:
    """Reconstruct C_ij = integral dOmega I (delta_ij - n_i n_j) from J^0_0,J^2_Q."""
    j00 = complex(J.get((0, 0), 0.0))
    if abs(j00.imag) > 1e-12 * max(1.0, abs(j00)):
        raise ValidationError("J^0_0 must be real for scalar intensity radiation")
    quad = np.array([complex(J.get((2, q), 0.0)) for q in _QS_2], dtype=complex)
    Q_int = 4.0 * math.pi * np.tensordot(_Q_PROJECTION, quad, axes=([2], [0]))
    C = (8.0 * math.pi / 3.0) * float(j00.real) * np.eye(3, dtype=complex) - Q_int
    # C_ij is real symmetric for unpolarized scalar intensity.
    if np.max(np.abs(C.imag)) <= 1e-11 * max(1.0, float(np.max(np.abs(C.real)))):
        C = C.real.astype(complex)
    return np.asarray(C, dtype=complex)


def _complex_dict_to_real_arrays(
    data: dict[tuple[int, int], complex], kmax: int
) -> dict[str, Any]:
    out = {}
    for K in range(0, kmax + 1):
        if K == 1:
            # Unpolarized scalar radiation has zero rank-1 moments.
            for Q in (-1, 0, 1):
                out[f"J_{K}_{Q}"] = {"real": 0.0, "imag": 0.0}
            continue
        for Q in range(-K, K + 1):
            val = complex(data.get((K, Q), 0.0))
            out[f"J_{K}_{Q}"] = {"real": float(val.real), "imag": float(val.imag)}
    return out


@dataclass(frozen=True)
class RadiationTensors:
    """Radiation moments at one frequency in a named frame."""

    frequency_hz: float
    frame: Frame
    kmax: int
    J: dict[tuple[int, int], complex]
    n: dict[tuple[int, int], complex]
    C_cartesian: np.ndarray
    component_count: int = 0
    isotropic_background_count: int = 0
    angular_quadrature_metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def nbar(self) -> float:
        return float(complex(self.n[(0, 0)]).real)

    @property
    def mean_intensity_J00(self) -> float:
        return float(complex(self.J[(0, 0)]).real)

    @property
    def anisotropy_ratio(self) -> float:
        """J^2_0/J^0_0 in this frame (EQ-027 when the field is axisymmetric)."""
        j00 = float(complex(self.J[(0, 0)]).real)
        if j00 == 0.0:
            return 0.0
        j20 = complex(self.J.get((2, 0), 0.0))
        return float(j20.real / j00)

    def is_axisymmetric_about_z(self, relative_tolerance: float = 1e-10) -> bool:
        j00 = abs(complex(self.J[(0, 0)]))
        scale = max(j00, 1e-300)
        for K in range(1, min(self.kmax, 2) + 1):
            for Q in range(-K, K + 1):
                if Q == 0:
                    continue
                if abs(complex(self.J.get((K, Q), 0.0))) > relative_tolerance * scale:
                    return False
        return True

    def hermiticity_error(self) -> float:
        scale = max(abs(complex(self.J[(0, 0)])), 1e-300)
        err = 0.0
        for (K, Q), val in self.J.items():
            if Q <= 0:
                continue
            q_counter = -Q
            partner = complex(self.J.get((K, q_counter), 0.0))
            expected = (-1.0 if Q % 2 else 1.0) * np.conj(val)
            err = max(err, abs(partner - expected))
        return float(err / scale)

    def occupation_component(self, K: int, Q: int) -> complex:
        return complex(self.n[(K, Q)])

    def tensor_component(self, K: int, Q: int) -> complex:
        return complex(self.J[(K, Q)])

    def to_dict(self) -> dict[str, Any]:
        return {
            "frequency_hz": float(self.frequency_hz),
            "frame": self.frame.name,
            "kmax": int(self.kmax),
            "J_components": _complex_dict_to_real_arrays(self.J, self.kmax),
            "n_components": _complex_dict_to_real_arrays(self.n, self.kmax),
            "nbar": self.nbar,
            "mean_intensity_J00_W_m-2_Hz-1_sr-1": self.mean_intensity_J00,
            "anisotropy_ratio_J20_over_J00": self.anisotropy_ratio,
            "is_axisymmetric_about_z": self.is_axisymmetric_about_z(),
            "hermiticity_error_relative": self.hermiticity_error(),
            "C_cartesian_real": self.C_cartesian.real.tolist(),
            "C_cartesian_imag": self.C_cartesian.imag.tolist(),
            "component_count": int(self.component_count),
            "isotropic_background_count": int(self.isotropic_background_count),
            "angular_quadrature_metadata": dict(self.angular_quadrature_metadata),
        }


@dataclass(frozen=True)
class RadiationTensorSpectrum:
    """Radiation moments evaluated on a frequency grid."""

    frequencies_hz: np.ndarray
    frame: Frame
    kmax: int
    J: dict[tuple[int, int], np.ndarray]
    n: dict[tuple[int, int], np.ndarray]
    C_cartesian: np.ndarray  # shape (N,3,3)
    component_count: int = 0
    isotropic_background_count: int = 0
    angular_quadrature_metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        nu = np.asarray(self.frequencies_hz, dtype=float)
        if nu.ndim != 1 or nu.size == 0:
            raise ValidationError("frequencies_hz must be a non-empty 1-D array")
        if not np.all(np.isfinite(nu)) or np.any(nu <= 0.0):
            raise ValidationError("frequencies_hz must be finite and > 0")
        C = np.asarray(self.C_cartesian, dtype=complex)
        if C.shape != (nu.size, 3, 3):
            raise ValidationError("C_cartesian must have shape (N,3,3)")
        nu = nu.copy()
        nu.setflags(write=False)
        object.__setattr__(self, "frequencies_hz", nu)
        object.__setattr__(self, "C_cartesian", C.copy())

    def at_index(self, index: int) -> RadiationTensors:
        if index < 0:
            index += self.frequencies_hz.size
        if not (0 <= index < self.frequencies_hz.size):
            raise IndexError(index)
        J = {key: complex(val[index]) for key, val in self.J.items()}
        n = {key: complex(val[index]) for key, val in self.n.items()}
        return RadiationTensors(
            frequency_hz=float(self.frequencies_hz[index]),
            frame=self.frame,
            kmax=self.kmax,
            J=J,
            n=n,
            C_cartesian=np.asarray(self.C_cartesian[index], dtype=complex).copy(),
            component_count=self.component_count,
            isotropic_background_count=self.isotropic_background_count,
            angular_quadrature_metadata=dict(self.angular_quadrature_metadata),
        )

    def anisotropy_ratio_spectrum(self) -> np.ndarray:
        j00 = np.real(self.J[(0, 0)])
        out = np.zeros_like(j00, dtype=float)
        if (2, 0) not in self.J:
            return out
        j20 = np.real(self.J[(2, 0)])
        mask = j00 != 0.0
        out[mask] = j20[mask] / j00[mask]
        return out


# ---------------------------------------------------------------------------
# Precomputed tensor table
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PrecomputedRadiationTensorTable:
    """Tabulated J^K_Q(nu) moments (K=0,2 allowed; unpolarized scalar field)."""

    frequencies_hz: np.ndarray
    J: dict[tuple[int, int], np.ndarray]
    provenance: str = "user supplied precomputed radiation tensors"

    def __post_init__(self) -> None:
        nu = _finite_positive_array(self.frequencies_hz, "frequencies_hz")
        allowed = {(0, 0)} | {(2, q) for q in range(-2, 3)}
        J: dict[tuple[int, int], np.ndarray] = {}
        for key in allowed:
            arr = np.asarray(self.J.get(key, np.zeros(nu.size)), dtype=complex)
            if arr.shape != (nu.size,):
                raise ValidationError(
                    f"precomputed J component {key} must have shape ({nu.size},)"
                )
            if not np.all(np.isfinite(arr.real)) or not np.all(np.isfinite(arr.imag)):
                raise ValidationError(f"precomputed J component {key} is non-finite")
            J[key] = arr.copy()
        # Check Hermiticity/real-intensity symmetry and non-negative J00.
        for q in (1, 2):
            lhs = J[(2, -q)]
            rhs = (-1.0 if q % 2 else 1.0) * np.conj(J[(2, q)])
            scale = np.maximum(np.abs(J[(2, q)]), 1e-300)
            if np.any(np.abs(lhs - rhs) > 1e-9 * np.maximum(scale, 1.0)):
                raise ValidationError(
                    f"precomputed J^2_{{-{q}}} violates J^K_-Q=(-1)^Q (J^K_Q)*"
                )
        if np.any(np.abs(J[(0, 0)].imag) > 1e-12 * np.maximum(np.abs(J[(0, 0)]), 1.0)):
            raise ValidationError("precomputed J^0_0 must be real")
        if np.any(J[(0, 0)].real < -1e-14 * np.maximum(np.abs(J[(0, 0)]), 1.0)):
            raise ValidationError("precomputed J^0_0 must be non-negative")
        self._check_complex_arrays(J, nu)
        object.__setattr__(self, "frequencies_hz", nu)
        object.__setattr__(self, "J", J)

    @staticmethod
    def _check_complex_arrays(
        J: dict[tuple[int, int], np.ndarray], nu: np.ndarray
    ) -> None:
        for key, arr in J.items():
            if not np.all(np.isfinite(arr)):
                raise ValidationError(f"precomputed J component {key} is non-finite")

    def evaluate(self, frequency_hz: float) -> dict[tuple[int, int], complex]:
        nu = float(frequency_hz)
        if not math.isfinite(nu) or nu <= 0.0:
            raise ValidationError("frequency must be finite and > 0")
        grid = self.frequencies_hz
        if grid.size == 1:
            tol = max(1e-9 * float(grid[0]), 1e-6)
            if abs(nu - float(grid[0])) > tol:
                raise ValidationError(
                    "single-point precomputed radiation tensor table cannot be "
                    "evaluated away from its frequency"
                )
            return {key: complex(arr[0]) for key, arr in self.J.items()}
        if nu < float(grid[0]) * (1.0 - 1e-12) or nu > float(grid[-1]) * (1.0 + 1e-12):
            raise ValidationError(
                f"frequency {nu:.6e} Hz outside precomputed tensor table range "
                f"[{grid[0]:.6e}, {grid[-1]:.6e}] Hz; no silent extrapolation"
            )
        out = {}
        for key, arr in self.J.items():
            re = np.interp(nu, grid, arr.real)
            im = np.interp(nu, grid, arr.imag)
            out[key] = complex(float(re), float(im))
        return out


# ---------------------------------------------------------------------------
# RadiationField
# ---------------------------------------------------------------------------


def _perpendicular_basis(n_center: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Right-handed orthonormal e1,e2 with e1 x e2 = n_center."""
    n = normalize_vector(n_center, "center_direction")
    for candidate in (
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
    ):
        e1 = candidate - n * float(np.dot(n, candidate))
        if np.linalg.norm(e1) > 1e-10:
            e1 = normalize_vector(e1, "disk basis")
            break
    else:  # pragma: no cover
        raise ValidationError("could not construct disk basis")
    e2 = normalize_vector(np.cross(n, e1), "disk basis")
    return e1, e2


@dataclass(frozen=True)
class RadiationField:
    """Unpolarized radiation field: directional components and/or tensor table.

    The field is angle-integrated into J^K_Q and n^K_Q for atomic pumping.
    It is not the same object as an emergent/transfer Stokes boundary.
    """

    components: tuple[DirectionalComponent, ...] = ()
    isotropic_backgrounds: tuple[IsotropicBackground, ...] = ()
    frame: Frame = field(default_factory=Frame.world)
    tensor_table: PrecomputedRadiationTensorTable | None = None
    label: str = "custom_radiation_field"
    provenance: dict[str, Any] = field(default_factory=dict)
    quadrature_metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        comps = tuple(self.components)
        bgs = tuple(self.isotropic_backgrounds)
        if not all(isinstance(c, DirectionalComponent) for c in comps):
            raise ValidationError(
                "all components must be DirectionalComponent instances"
            )
        if not all(isinstance(b, IsotropicBackground) for b in bgs):
            raise ValidationError(
                "all isotropic_backgrounds must be IsotropicBackground instances"
            )
        if not isinstance(self.frame, Frame):
            raise ValidationError("frame must be a Frame instance")
        if self.tensor_table is not None and (comps or bgs):
            raise ValidationError(
                "a RadiationField cannot mix precomputed tensor_table with "
                "directional/isotropic components"
            )
        if self.tensor_table is None and not comps and not bgs:
            raise ValidationError(
                "RadiationField requires at least one component, an isotropic "
                "background, or a precomputed tensor_table"
            )
        object.__setattr__(self, "components", comps)
        object.__setattr__(self, "isotropic_backgrounds", bgs)
        object.__setattr__(self, "provenance", dict(self.provenance))
        object.__setattr__(self, "quadrature_metadata", dict(self.quadrature_metadata))

    # ----------------------------------------------------------- constructors
    @classmethod
    def collimated_beam(
        cls,
        direction: Any,
        spectrum: Spectrum,
        *,
        dilution: float | None = None,
        solid_angle_sr: float | None = None,
        frame: Frame | None = None,
        label: str = "collimated_beam",
        provenance: dict[str, Any] | None = None,
    ) -> "RadiationField":
        """Single unpolarized direction with explicit dilution/solid angle."""
        if (dilution is None) == (solid_angle_sr is None):
            raise ValidationError(
                "provide exactly one of dilution=Omega/(4*pi) or solid_angle_sr"
            )
        if dilution is not None:
            W = float(dilution)
            if not math.isfinite(W) or W <= 0.0 or W > 1.0 + 1e-12:
                raise ValidationError("beam dilution must be in (0, 1]")
            omega = 4.0 * math.pi * W
        else:
            omega = float(solid_angle_sr)  # validated in component
        comp = DirectionalComponent(
            direction=direction,
            solid_angle_sr=omega,
            spectrum=spectrum,
            label=label,
            provenance="single-direction beam; solid angle = 4*pi*W",
        )
        prov = {
            "model": "single_unpolarized_beam",
            "beam_solid_angle_sr": omega,
            "beam_dilution": omega / (4.0 * math.pi),
            "radiation_input_explicit": True,
        }
        if provenance:
            prov.update(provenance)
        return cls(
            components=(comp,),
            frame=frame or Frame.world(),
            label=label,
            provenance=prov,
        )

    @classmethod
    def uniform_isotropic(
        cls,
        spectrum: Spectrum,
        *,
        frame: Frame | None = None,
        label: str = "isotropic_unpolarized",
        provenance: dict[str, Any] | None = None,
    ) -> "RadiationField":
        prov = {"model": "explicit_uniform_isotropic_background"}
        if provenance:
            prov.update(provenance)
        return cls(
            isotropic_backgrounds=(IsotropicBackground(spectrum=spectrum),),
            frame=frame or Frame.world(),
            label=label,
            provenance=prov,
        )

    @classmethod
    def from_components(
        cls,
        components: Sequence[DirectionalComponent],
        *,
        isotropic_backgrounds: Sequence[IsotropicBackground] = (),
        frame: Frame | None = None,
        label: str = "multi_directional_field",
        provenance: dict[str, Any] | None = None,
        quadrature_metadata: dict[str, Any] | None = None,
    ) -> "RadiationField":
        return cls(
            components=tuple(components),
            isotropic_backgrounds=tuple(isotropic_backgrounds),
            frame=frame or Frame.world(),
            label=label,
            provenance=provenance or {"model": "multi_directional_unpolarized"},
            quadrature_metadata=quadrature_metadata or {},
        )

    @classmethod
    def from_direction_table(
        cls,
        directions: Any,
        spectra: Sequence[Spectrum] | Spectrum,
        angular_weights: Any,
        *,
        weight_type: str = "solid_angle",
        frame: Frame | None = None,
        label: str = "tabulated_directional_field",
        provenance: dict[str, Any] | None = None,
        quadrature_metadata: dict[str, Any] | None = None,
    ) -> "RadiationField":
        """Build from directions and per-direction spectra/angular weights.

        weight_type='solid_angle': weights are solid angles in sr.
        weight_type='dilution': weights are Omega/(4*pi), converted explicitly.
        """
        dirs = np.asarray(directions, dtype=float)
        if dirs.ndim == 1:
            dirs = dirs.reshape(1, 3)
        if dirs.ndim != 2 or dirs.shape[1] != 3 or dirs.shape[0] == 0:
            raise ValidationError("directions must have shape (N,3)")
        weights = np.asarray(angular_weights, dtype=float).reshape(-1)
        n = dirs.shape[0]
        if weights.shape != (n,):
            raise ValidationError("angular_weights must have one entry per direction")
        if np.any(~np.isfinite(weights)) or np.any(weights <= 0.0):
            raise ValidationError("angular weights must be finite and > 0")
        if weight_type == "solid_angle":
            omegas = weights
        elif weight_type == "dilution":
            if np.any(weights > 1.0 + 1e-12):
                raise ValidationError("dilution weights must be <= 1")
            omegas = 4.0 * math.pi * weights
        else:
            raise ValidationError("weight_type must be 'solid_angle' or 'dilution'")
        if isinstance(spectra, Spectrum):
            spec_list = [spectra] * n
        else:
            spec_list = list(spectra)
            if len(spec_list) != n:
                raise ValidationError(
                    "spectra list must have one Spectrum per direction"
                )
        comps = []
        for i in range(n):
            comps.append(
                DirectionalComponent(
                    direction=dirs[i],
                    solid_angle_sr=float(omegas[i]),
                    spectrum=spec_list[i],
                    label=f"table_node_{i}",
                    provenance="from direction table",
                )
            )
        prov = {
            "model": "tabulated_directional_unpolarized",
            "weight_type": weight_type,
        }
        if provenance:
            prov.update(provenance)
        meta = {"method": "explicit_direction_table", "n_directions": n}
        if quadrature_metadata:
            meta.update(quadrature_metadata)
        return cls(
            components=tuple(comps),
            frame=frame or Frame.world(),
            label=label,
            provenance=prov,
            quadrature_metadata=meta,
        )

    @classmethod
    def stellar_disk(
        cls,
        center_direction: Any,
        angular_radius_rad: float,
        spectrum: Spectrum | None = None,
        limb_darkening: LimbDarkening | None = None,
        *,
        frame: Frame | None = None,
        n_mu: int = 24,
        n_phi: int = 32,
        intensity_law: Callable[[float, float], float] | None = None,
        frequency_grid_hz: Any | None = None,
        label: str = "finite_stellar_disk",
        provenance: dict[str, Any] | None = None,
    ) -> "RadiationField":
        """Finite unpolarized stellar disk with explicit CLV quadrature (EQ-029).

        The disk is a cone of angular radius alpha around center_direction,
        represented by Gauss-Legendre quadrature in cos(beta) over
        [cos alpha, 1] and uniform azimuth quadrature.  Solid-angle weights sum
        to 2*pi*(1-cos alpha).  For a ray at disk angle beta from the center,
        the stellar-surface emission cosine is
        mu_star = sqrt(1 - sin(beta)^2 / sin(alpha)^2) (exact spherical-star
        geometry; reduces to cos(beta) for a flat disk), and the local
        intensity is spectrum(nu)*limb_darkening(mu_star).  Alternatively an
        absolute user intensity_law(mu_star, frequency_hz) may be supplied
        together with an explicit frequency_grid_hz; it is sampled into
        tabulated spectra without extrapolation.
        """
        alpha = float(angular_radius_rad)
        if not math.isfinite(alpha) or alpha <= 0.0 or alpha >= math.pi / 2.0:
            raise ValidationError("angular_radius_rad must satisfy 0 < alpha < pi/2")
        n_mu_i = int(n_mu)
        n_phi_i = int(n_phi)
        if n_mu_i < 2 or n_phi_i < 4:
            raise ValidationError("stellar disk quadrature needs n_mu>=2 and n_phi>=4")
        if intensity_law is not None:
            if frequency_grid_hz is None:
                raise ValidationError(
                    "intensity_law requires an explicit frequency_grid_hz for tabulation"
                )
            if spectrum is not None or limb_darkening is not None:
                raise ValidationError(
                    "provide either intensity_law or spectrum+limb_darkening, not both"
                )
            freq_grid = _finite_positive_array(frequency_grid_hz, "frequency_grid_hz")
            if freq_grid.size < 2:
                raise ValidationError(
                    "intensity_law frequency grid needs at least 2 points"
                )
            if not callable(intensity_law):
                raise ValidationError(
                    "intensity_law must be callable(mu, frequency_hz)"
                )
        else:
            if spectrum is None:
                raise ValidationError(
                    "stellar disk requires spectrum (or intensity_law with frequency grid)"
                )
            if not isinstance(spectrum, Spectrum):
                raise ValidationError("spectrum must be a Spectrum")
            ld = limb_darkening or LimbDarkening.uniform()
            if not isinstance(ld, LimbDarkening):
                raise ValidationError("limb_darkening must be a LimbDarkening")
            limb_darkening = ld
            freq_grid = None

        n_c = normalize_vector(center_direction, "center_direction")
        e1, e2 = _perpendicular_basis(n_c)
        # Gauss-Legendre on u = cos(beta) in [cos(alpha), 1].
        u_min = math.cos(alpha)
        nodes, weights = np.polynomial.legendre.leggauss(n_mu_i)
        u = 0.5 * (1.0 - u_min) * nodes + 0.5 * (1.0 + u_min)
        du = 0.5 * (1.0 - u_min) * weights
        dphi = 2.0 * math.pi / n_phi_i
        sin_alpha = math.sin(alpha)
        comps: list[DirectionalComponent] = []
        mu_stars: list[float] = []
        for j in range(n_mu_i):
            cosb = float(np.clip(u[j], -1.0, 1.0))
            sinb = math.sqrt(max(0.0, 1.0 - cosb * cosb))
            beta = math.acos(cosb)
            ratio = min(1.0, max(0.0, sinb / sin_alpha))
            mu_star = math.sqrt(max(0.0, 1.0 - ratio * ratio))
            mu_stars.append(mu_star)
            if intensity_law is not None:
                vals = np.array(
                    [float(intensity_law(mu_star, float(f))) for f in freq_grid],
                    dtype=float,
                )
                if not np.all(np.isfinite(vals)) or np.any(vals < 0.0):
                    raise ValidationError(
                        "intensity_law returned non-finite/negative values"
                    )
                spec = Spectrum.from_intensity(
                    freq_grid,
                    vals,
                    provenance="sampled from user absolute intensity_law(mu, nu)",
                )
            else:
                assert spectrum is not None and limb_darkening is not None
                ld_val = float(limb_darkening.evaluate(mu_star))
                spec = spectrum.scaled(
                    ld_val, note=f"stellar-disk limb darkening at mu_star={mu_star:.6f}"
                )
            solid = float(du[j]) * dphi
            beta_cache = beta
            for k in range(n_phi_i):
                phi = k * dphi
                direction = (
                    cosb * n_c
                    + math.sin(beta_cache) * math.cos(phi) * e1
                    + math.sin(beta_cache) * math.sin(phi) * e2
                )
                comps.append(
                    DirectionalComponent(
                        direction=direction,
                        solid_angle_sr=solid,
                        spectrum=spec,
                        label=f"disk_node_{j}_{k}",
                        provenance=(
                            "finite-disk Gauss-Legendre/azimuth quadrature "
                            f"(n_mu={n_mu_i}, n_phi={n_phi_i})"
                        ),
                    )
                )
        prov = {
            "model": "finite_unpolarized_stellar_disk",
            "angular_radius_rad": alpha,
            "angular_radius_deg": math.degrees(alpha),
            "limb_darkening": (
                limb_darkening.to_dict() if limb_darkening is not None else None
            ),
            "intensity_law_sampled": intensity_law is not None,
            "center_direction": [float(v) for v in n_c],
            "total_solid_angle_sr": 2.0 * math.pi * (1.0 - math.cos(alpha)),
            "small_disk_dilution": (1.0 - math.cos(alpha)) / 2.0,
            "flat_disk_mu_relation": "exact spherical-star mu=sqrt(1-sin^2(beta)/sin^2(alpha))",
        }
        if provenance:
            prov.update(provenance)
        meta = {
            "method": "gauss_legendre_in_cos_beta_and_uniform_azimuth",
            "n_mu": n_mu_i,
            "n_phi": n_phi_i,
            "u_nodes_cos_beta": [float(v) for v in u],
            "du_solid_angle_weights": [float(v) for v in du],
            "dphi_rad": float(dphi),
            "mu_star_ring_values": mu_stars,
        }
        return cls(
            components=tuple(comps),
            frame=frame or Frame.world(),
            label=label,
            provenance=prov,
            quadrature_metadata=meta,
        )

    @classmethod
    def uniform_hemisphere(
        cls,
        axis_direction: Any,
        spectrum: Spectrum,
        *,
        frame: Frame | None = None,
        n_mu: int = 16,
        n_phi: int = 16,
        label: str = "uniform_hemisphere",
        provenance: dict[str, Any] | None = None,
    ) -> "RadiationField":
        """Uniform unpolarized hemisphere centered on axis_direction."""
        axis = normalize_vector(axis_direction, "axis_direction")
        e1, e2 = _perpendicular_basis(axis)
        nodes, weights = np.polynomial.legendre.leggauss(int(n_mu))
        # mu in [0,1], integral dmu weight -> solid angle dmu dphi.
        mu = 0.5 * (nodes + 1.0)
        dmu = 0.5 * weights
        dphi = 2.0 * math.pi / int(n_phi)
        comps = []
        for j in range(int(n_mu)):
            c = float(mu[j])
            s = math.sqrt(max(0.0, 1.0 - c * c))
            for k in range(int(n_phi)):
                phi = k * dphi
                d = c * axis + s * math.cos(phi) * e1 + s * math.sin(phi) * e2
                comps.append(
                    DirectionalComponent(
                        direction=d,
                        solid_angle_sr=float(dmu[j]) * dphi,
                        spectrum=spectrum,
                        label=f"hemisphere_node_{j}_{k}",
                        provenance="uniform hemisphere quadrature",
                    )
                )
        prov = {
            "model": "uniform_unpolarized_hemisphere",
            "axis_direction": [float(v) for v in axis],
            "total_solid_angle_sr": 2.0 * math.pi,
        }
        if provenance:
            prov.update(provenance)
        meta = {
            "method": "gauss_legendre_in_mu_and_uniform_azimuth",
            "n_mu": int(n_mu),
            "n_phi": int(n_phi),
        }
        return cls(
            components=tuple(comps),
            frame=frame or Frame.world(),
            label=label,
            provenance=prov,
            quadrature_metadata=meta,
        )

    @classmethod
    def from_precomputed_tensors(
        cls,
        frequencies_hz: Any,
        J_tensors: dict[tuple[int, int], Any],
        *,
        frame: Frame | None = None,
        label: str = "precomputed_radiation_tensors",
        provenance: str = "user supplied precomputed J^K_Q table",
    ) -> "RadiationField":
        table = PrecomputedRadiationTensorTable(
            frequencies_hz=frequencies_hz,
            J={k: np.asarray(v, dtype=complex) for k, v in J_tensors.items()},
            provenance=provenance,
        )
        return cls(
            tensor_table=table,
            frame=frame or Frame.world(),
            label=label,
            provenance={
                "model": "precomputed_radiation_tensor_table",
                "provenance": provenance,
            },
        )

    # -------------------------------------------------------------- operations
    def total_directional_solid_angle_sr(self) -> float:
        return float(sum(c.solid_angle_sr for c in self.components))

    def directional_dilution_sum(self) -> float:
        return self.total_directional_solid_angle_sr() / (4.0 * math.pi)

    def describe(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "frame": self.frame.name,
            "n_directional_components": len(self.components),
            "n_isotropic_backgrounds": len(self.isotropic_backgrounds),
            "total_directional_solid_angle_sr": self.total_directional_solid_angle_sr(),
            "directional_dilution_sum": self.directional_dilution_sum(),
            "has_precomputed_tensor_table": self.tensor_table is not None,
            "provenance": dict(self.provenance),
            "quadrature_metadata": dict(self.quadrature_metadata),
        }

    def _compute_arrays(
        self, frequencies_hz: np.ndarray, kmax: int
    ) -> tuple[
        dict[tuple[int, int], np.ndarray], dict[tuple[int, int], np.ndarray], np.ndarray
    ]:
        if kmax not in (0, 2):
            raise ValidationError(
                "radiation tensors are implemented for kmax=0 or 2 (unpolarized)"
            )
        nu = np.asarray(frequencies_hz, dtype=float)
        nf = nu.size
        keys: list[tuple[int, int]] = [(0, 0)]
        if kmax >= 2:
            keys += [(2, q) for q in range(-2, 3)]
        J = {key: np.zeros(nf, dtype=complex) for key in keys}
        C = np.zeros((nf, 3, 3), dtype=complex)
        c = SPEED_OF_LIGHT.value
        h = PLANCK_CONSTANT.value
        if self.tensor_table is not None:
            for i, freq in enumerate(nu):
                vals = self.tensor_table.evaluate(float(freq))
                for key in keys:
                    J[key][i] = vals.get(key, 0.0)
                C[i] = cartesian_field_tensor_from_radiation_moments(vals)
        else:
            for comp in self.components:
                I = np.asarray(comp.spectrum.intensity_at(nu), dtype=float)
                T = {
                    key: np.asarray(
                        angular_tensor_function(key[0], key[1], comp.direction[None, :])
                    ).reshape(())
                    for key in keys
                }
                w = comp.solid_angle_sr / (4.0 * math.pi)
                for key in keys:
                    J[key] += w * I * T[key]
                dyadic = np.eye(3, dtype=complex) - np.outer(
                    comp.direction, comp.direction
                )
                C += (comp.solid_angle_sr * I)[:, None, None] * dyadic[None, :, :]
            for bg in self.isotropic_backgrounds:
                I = np.asarray(bg.spectrum.intensity_at(nu), dtype=float)
                J[(0, 0)] += I
                C += ((8.0 * math.pi / 3.0) * I)[:, None, None] * np.eye(
                    3, dtype=complex
                )[None, :, :]
        # Occupation tensors EQ-025 (dimensionless).
        n_fac = (c * c / (2.0 * h * nu**3)).astype(float)
        n = {key: n_fac * J[key] for key in keys}
        # Guard against tiny complex noise in J00 / hermiticity but keep complex
        # components for Q != 0; no silent clipping of physical values.
        if np.any(np.abs(J[(0, 0)].imag) > 1e-10 * np.maximum(np.abs(J[(0, 0)]), 1.0)):
            raise ValidationError("internal error: radiation tensor J^0_0 is not real")
        J[(0, 0)] = J[(0, 0)].real + 0j
        n[(0, 0)] = n[(0, 0)].real + 0j
        if kmax == 0:
            # still compute C from the scalar/quadrupole? If kmax=0 with
            # anisotropic field C cannot be reconstructed; we already computed
            # direct C above for components, but for tensor_table we used all
            # keys from table evaluation (includes quadrupole) so C is valid.
            pass
        return J, n, C

    def tensor_spectrum(
        self, frequencies_hz: Any, *, kmax: int = 2
    ) -> RadiationTensorSpectrum:
        nu = np.atleast_1d(np.asarray(frequencies_hz, dtype=float))
        if nu.ndim != 1 or nu.size == 0:
            raise ValidationError("frequencies_hz must be a scalar or 1-D array")
        if np.any(~np.isfinite(nu)) or np.any(nu <= 0.0):
            raise ValidationError("frequencies_hz must be finite and > 0")
        J, n, C = self._compute_arrays(nu, kmax)
        return RadiationTensorSpectrum(
            frequencies_hz=nu,
            frame=self.frame,
            kmax=kmax,
            J=J,
            n=n,
            C_cartesian=C,
            component_count=len(self.components),
            isotropic_background_count=len(self.isotropic_backgrounds),
            angular_quadrature_metadata=dict(self.quadrature_metadata),
        )

    def tensors_at(self, frequency_hz: float, *, kmax: int = 2) -> RadiationTensors:
        freq = float(frequency_hz)
        if not math.isfinite(freq) or freq <= 0.0:
            raise ValidationError("frequency_hz must be finite and > 0")
        spec = self.tensor_spectrum(np.array([freq]), kmax=kmax)
        return spec.at_index(0)

    def in_frame(self, target_frame: Frame) -> "RadiationField":
        """Return an equivalent field whose directions/tensors are in target_frame."""
        if not isinstance(target_frame, Frame):
            raise ValidationError("target_frame must be a Frame")
        if (
            target_frame is self.frame
            or target_frame.name == self.frame.name
            and np.allclose(target_frame.axes, self.frame.axes, atol=1e-14)
        ):
            return self
        R = self.frame.rotation_to(target_frame)  # v_target = R v_source
        new_comps = []
        for comp in self.components:
            d_new = R @ comp.direction
            new_comps.append(
                DirectionalComponent(
                    direction=d_new,
                    solid_angle_sr=comp.solid_angle_sr,
                    spectrum=comp.spectrum,
                    label=comp.label,
                    provenance=comp.provenance + "; frame-rotated",
                )
            )
        new_table = None
        if self.tensor_table is not None:
            # Rotate every tabulated J component (K=0,2; K=1 zero).
            freqs = self.tensor_table.frequencies_hz
            newJ: dict[tuple[int, int], np.ndarray] = {}
            for K in (0, 2):
                qs = list(range(-K, K + 1))
                D = tensor_rotation_matrix(K, R)
                old_block = np.zeros((freqs.size, len(qs)), dtype=complex)
                for j, q in enumerate(qs):
                    old_block[:, j] = self.tensor_table.J.get((K, q), 0.0)
                rotated = old_block @ D.T
                for j, q in enumerate(qs):
                    newJ[(K, q)] = rotated[:, j]
            new_table = PrecomputedRadiationTensorTable(
                frequencies_hz=freqs,
                J=newJ,
                provenance=self.tensor_table.provenance + "; frame-rotated",
            )
        prov = dict(self.provenance)
        prov["frame_rotation"] = {
            "source_frame": self.frame.name,
            "target_frame": target_frame.name,
            "matrix_source_to_target": [[float(v) for v in row] for row in R],
        }
        return RadiationField(
            components=tuple(new_comps),
            isotropic_backgrounds=self.isotropic_backgrounds,
            frame=target_frame,
            tensor_table=new_table,
            label=self.label,
            provenance=prov,
            quadrature_metadata=self.quadrature_metadata,
        )
