"""Polarized emission and absorption coefficients for He I 10830 (polarized-synthesis stage).

The calculation works in the field-dressed eigenbasis of the adopted atomic
model at the specified magnetic-field magnitude.  The coupled-basis radiation/SEE stage
density matrices are transformed into that eigenbasis and combined with the
exact field-dressed electric-dipole matrix elements (actual SI C m values
derived from NIST Einstein A coefficients) to form emission and complex
absorption response matrices in the observer sky basis.

Conventions
-----------
* Field-dressed states have definite M and are eigenvectors of H_atom+H_B.
* Dipole matrix elements are ``D_{alpha beta,i} = <alpha| d_i |beta>`` in the
  observer sky basis, with the observer frame z = k toward the observer.
* Absorption response matrix (lower density matrix rho_l)::

      M_abs_ij(nu) = sum_{alpha,beta1,beta2} rho_l[beta2,beta1]
                     D_{alpha beta2,i} D^*_{alpha beta1,j} phi_c(nu)

* Stimulated-emission response matrix (upper density matrix rho_u)::

      M_stim_ij(nu) = sum_{beta,alpha1,alpha2} rho_u[alpha2,alpha1]
                      D_{alpha1 beta,i} D^*_{alpha2 beta,j} phi_c(nu)

* Emission field coherency (upper density matrix; conjugated emitted-field
  amplitude appropriate to the EQ-063a field convention)::

      J^em_ij(nu) = sum_{beta,alpha1,alpha2} rho_u[alpha1,alpha2]
                    D^*_{alpha1 beta,i} D_{alpha2 beta,j} Re[phi(nu)]

* Net absorption/dichroism/pre-stimulated matrices are split into Hermitian
  real and imaginary parts.  For a Hermitian 2x2 matrix H in the observer sky
  basis: ``h_I=(H_xx+H_yy)/2``, ``h_Q=(H_xx-H_yy)/2``,
  ``h_U=Re H_xy``, ``h_V=-Im H_xy``.  Real parts give
  ``eta_I,Q,U,V``; imaginary parts give magneto-optical
  ``rho_Q,U,V = -h_Q,U,V`` following the EQ-065 propagation-matrix pattern.
* Emission Stokes components are ``[J_xx+J_yy, J_xx-J_yy, 2 Re J_xy,
  2 Im J_xy]`` with pair frequency prefactor
  ``n_tot h nu (2 pi nu)^3/(8 pi^2 eps0 hbar c^3)``.
* Absorption prefactor is ``n_tot pi nu/(eps0 hbar c)`` for the complex
  response matrix.  The relative emission/absorption normalization yields
  Stokes-wise Kirchhoff detailed balance in LTE.

Coherence pairs (off-diagonal density-matrix elements between field-dressed
states) use a line profile centered at the mean of their two transition
frequencies and the mean upper-state decay rate.  This is an explicit
complete-redistribution multi-term approximation, recorded in diagnostics.
No continuum, stellar illumination geometry or planetary atmosphere is
included in this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Iterable

import numpy as np

from .atomic_system import HeIAtomicSystem
from .constants import (
    PLANCK_CONSTANT,
    REDUCED_PLANCK_CONSTANT,
    SPEED_OF_LIGHT,
    VACUUM_PERMITTIVITY,
)
from .coordinates import Frame, observer_frame
from .errors import ValidationError
from .line_profiles import LineProfileSpec
from .radiation_field import RadiationField
from .statistical_equilibrium import StatisticalEquilibriumResult
from .zeeman import (
    _field_dressed_term,
    _full_dipole_matrices,
    _full_vector_from_dressed,
)


POLARIZED_LINE_SCHEMA_VERSION = "1.0"
POLARIZED_LINE_CALCULATION_DATE = "2026-12-24"


def _actual_dipole_scale(A_ul_s: float, transition_frequency_hz: float) -> float:
    """Actual dipole magnitude scale (C m) for a normalized unit-strength block.

    A_ul = omega^3 |d|^2 / (3 pi eps0 hbar c^3), so for a unit normalized
    block sum |D|^2 = 1 the scale is d0 = sqrt(3 pi eps0 hbar c^3 A / omega^3).
    """
    eps0 = VACUUM_PERMITTIVITY.value
    hbar = REDUCED_PLANCK_CONSTANT.value
    c = SPEED_OF_LIGHT.value
    omega = 2.0 * math.pi * float(transition_frequency_hz)
    if A_ul_s <= 0.0 or omega <= 0.0:
        raise ValidationError("A_ul and frequency must be positive")
    return float(math.sqrt(3.0 * math.pi * eps0 * hbar * c**3 * A_ul_s / omega**3))


def _full_scaled_dipoles(
    system: HeIAtomicSystem,
) -> tuple[list[np.ndarray], dict[float, float]]:
    """Return full coupled-basis Cartesian dipole matrices [x,y,z] in C m."""
    norm_cart = _full_dipole_matrices(system)[1]
    scales: dict[float, float] = {}
    for J in sorted(system.transitions):
        tr = system.transitions[J]
        scales[J] = _actual_dipole_scale(tr.A_ul_s, tr.frequency_Hz)
    out = [np.zeros((system.n_upper, system.n_lower), dtype=complex) for _ in range(3)]
    for J in sorted(system.transitions):
        rows = system.indices_for_level("upper", J)
        s = scales[J]
        for i in range(3):
            out[i][rows, :] = s * norm_cart[i][rows, :]
    return out, scales


@dataclass
class _DressedTerm:
    term_key: str
    states: list[dict[str, Any]]
    U: np.ndarray  # coupled x field-dressed transformation
    energies_J: np.ndarray  # physical energies including term reference offset


def _build_dressed_term(
    system: HeIAtomicSystem,
    term_key: str,
    field_T: float,
    energies_cm_override: dict[float, float] | None = None,
) -> _DressedTerm:
    term = _field_dressed_term(
        system,
        term_key,
        float(field_T),
        energies_cm_override=energies_cm_override,
    )
    states: list[dict[str, Any]] = []
    for M in sorted(term["levels_by_M"]):
        for st in term["levels_by_M"][M]:
            states.append(st)
    n_coupled = system.n_lower if term_key == "lower" else system.n_upper
    U = np.zeros((n_coupled, len(states)), dtype=complex)
    energies = np.zeros(len(states), dtype=float)
    for col, st in enumerate(states):
        vec = _full_vector_from_dressed(system, term_key, st)
        U[:, col] = vec
        energies[col] = float(st["physical_energy_J"])
    # Verify orthonormality.
    ortho_err = float(np.max(np.abs(U.conj().T @ U - np.eye(len(states)))))
    if ortho_err > 1e-8:
        raise ValidationError(
            f"field-dressed transformation not unitary: {ortho_err:.3e}"
        )
    return _DressedTerm(term_key=term_key, states=states, U=U, energies_J=energies)


def _as_real_observer_frame(
    *,
    quantization_frame: Frame,
    observer_frame_object: Frame | None,
    line_of_sight_world: Iterable[float] | None,
    north_hint_world: Iterable[float],
) -> Frame:
    if observer_frame_object is not None and line_of_sight_world is not None:
        raise ValidationError(
            "supply either observer_frame_object or line_of_sight_world, not both"
        )
    if observer_frame_object is not None:
        obs = observer_frame_object
        if not isinstance(obs, Frame):
            raise ValidationError("observer_frame_object must be a Frame")
        return obs
    if line_of_sight_world is None:
        raise ValidationError(
            "observer geometry requires line_of_sight_world or observer_frame_object"
        )
    return observer_frame(line_of_sight_world, reference_north_world=north_hint_world)


def _hermitian_parts(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split M (N,2,2) into Hermitian R=(M+M^dagger)/2 and I=(M-M^dagger)/(2i)."""
    Md = np.swapaxes(M.conj(), -1, -2)
    HR = 0.5 * (M + Md)
    HI = (M - Md) / (2.0j)
    # Force exact Hermiticity against rounding.
    HR = 0.5 * (HR + np.swapaxes(HR.conj(), -1, -2))
    HI = 0.5 * (HI + np.swapaxes(HI.conj(), -1, -2))
    return HR, HI


def _hermitian_stokes_coeffs(H: np.ndarray) -> np.ndarray:
    """Map Hermitian (N,2,2) matrices to (4,N) [I,Q,U,V] coefficients."""
    if H.ndim != 3 or H.shape[1:] != (2, 2):
        raise ValidationError("Hermitian matrix array must have shape (N,2,2)")
    hI = 0.5 * (H[:, 0, 0] + H[:, 1, 1]).real
    hQ = 0.5 * (H[:, 0, 0] - H[:, 1, 1]).real
    hU = H[:, 0, 1].real
    hV = -H[:, 0, 1].imag
    return np.vstack([hI, hQ, hU, hV])


@dataclass
class PolarizedLineCoefficients:
    schema_version: str
    calculation_date: str
    atomic_model_id: str
    system_id: str
    frequency_hz: np.ndarray
    wavelength_vacuum_nm: np.ndarray
    number_density_m3: float
    magnetic_field_T: float
    emission: np.ndarray  # (4,N) W m^-3 Hz^-1 sr^-1
    eta_abs: np.ndarray  # (4,N) m^-1
    eta_stim: np.ndarray  # (4,N) m^-1
    eta_net: np.ndarray  # (4,N) m^-1
    rho_abs: np.ndarray  # (3,N) m^-1 [rho_Q,rho_U,rho_V]
    rho_stim: np.ndarray  # (3,N) m^-1
    rho_net: np.ndarray  # (3,N) m^-1
    line_profile: dict[str, Any]
    observer_frame: dict[str, Any]
    quantization_frame: dict[str, Any]
    diagnostics: dict[str, Any]
    assumptions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    missing_parameters: dict[str, Any] = field(default_factory=dict)
    propagation_matrix: np.ndarray | None = None

    def to_summary(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "calculation_date": self.calculation_date,
            "atomic_model": {
                "identifier": self.atomic_model_id,
                "system_id": self.system_id,
            },
            "frequency_hz": self.frequency_hz.tolist(),
            "wavelength_vacuum_nm": self.wavelength_vacuum_nm.tolist(),
            "number_density_m3": self.number_density_m3,
            "magnetic_field_T": self.magnetic_field_T,
            "units": {
                "frequency_hz": "Hz",
                "wavelength_vacuum_nm": "nm",
                "emission": "W m^-3 Hz^-1 sr^-1",
                "eta_abs": "m^-1",
                "eta_stim": "m^-1",
                "eta_net": "m^-1",
                "rho_abs": "m^-1",
                "rho_stim": "m^-1",
                "rho_net": "m^-1",
            },
            "emission": {
                name: self.emission[i].tolist()
                for i, name in enumerate(("I", "Q", "U", "V"))
            },
            "eta_abs": {
                name: self.eta_abs[i].tolist()
                for i, name in enumerate(("I", "Q", "U", "V"))
            },
            "eta_stim": {
                name: self.eta_stim[i].tolist()
                for i, name in enumerate(("I", "Q", "U", "V"))
            },
            "eta_net": {
                name: self.eta_net[i].tolist()
                for i, name in enumerate(("I", "Q", "U", "V"))
            },
            "rho_abs": {
                name: self.rho_abs[i].tolist() for i, name in enumerate(("Q", "U", "V"))
            },
            "rho_stim": {
                name: self.rho_stim[i].tolist()
                for i, name in enumerate(("Q", "U", "V"))
            },
            "rho_net": {
                name: self.rho_net[i].tolist() for i, name in enumerate(("Q", "U", "V"))
            },
            "line_profile": self.line_profile,
            "observer_frame": self.observer_frame,
            "quantization_frame": self.quantization_frame,
            "diagnostics": self.diagnostics,
            "assumptions": list(self.assumptions),
            "warnings": list(self.warnings),
            "missing_parameters": self.missing_parameters,
        }


def compute_polarized_line_coefficients(
    *,
    frequency_grid_hz: Iterable[float],
    number_density_m3: float,
    line_profile: LineProfileSpec,
    atomic_system: HeIAtomicSystem | None = None,
    density_result: StatisticalEquilibriumResult | None = None,
    rho_lower: np.ndarray | None = None,
    rho_upper: np.ndarray | None = None,
    magnetic_field_T: float | None = None,
    quantization_frame: Frame | None = None,
    observer_frame_object: Frame | None = None,
    line_of_sight_world: Iterable[float] | None = None,
    north_hint_world: Iterable[float] = (0.0, 0.0, 1.0),
    energies_cm_override: dict[float, float] | None = None,
    coherence_weight_threshold: float = 1e-18,
    compute_propagation_matrix: bool = True,
) -> PolarizedLineCoefficients:
    """Compute line emission, absorption, magneto-optical coefficients.

    The density matrices may be supplied through a density-matrix/magnetic solver
    ``StatisticalEquilibriumResult`` or explicitly as coupled-basis
    ``rho_lower``/``rho_upper``.  They are transformed to the field-dressed
    basis at ``magnetic_field_T`` (a non-negative scalar magnitude along the
    quantization z axis).  The observer sky frame defines EQ-063a x,y axes;
    its z axis is the propagation direction toward the observer.
    """
    if not isinstance(line_profile, LineProfileSpec):
        raise ValidationError("line_profile must be a LineProfileSpec")
    system = atomic_system or HeIAtomicSystem.load_default()
    if density_result is not None:
        if rho_lower is not None or rho_upper is not None:
            raise ValidationError(
                "supply either density_result or rho_lower/rho_upper, not both"
            )
        rho_l = np.asarray(density_result.rho_lower, dtype=complex)
        rho_u = np.asarray(density_result.rho_upper, dtype=complex)
        mag_summary = density_result.radiation_summary.get("magnetic_field_magnitude_T")
        if magnetic_field_T is None:
            if mag_summary is None:
                raise ValidationError(
                    "magnetic_field_T is required when it cannot be read from density_result"
                )
            B_T = float(mag_summary)
        else:
            B_T = float(magnetic_field_T)
            if mag_summary is not None and abs(B_T - float(mag_summary)) > 1e-8 * max(
                1.0, abs(float(mag_summary))
            ):
                raise ValidationError(
                    "magnetic_field_T does not match the field magnitude recorded in density_result"
                )
    else:
        if rho_lower is None or rho_upper is None:
            raise ValidationError(
                "supply density_result or both rho_lower and rho_upper"
            )
        if magnetic_field_T is None:
            raise ValidationError(
                "magnetic_field_T must be explicitly supplied with rho_lower/rho_upper"
            )
        B_T = float(magnetic_field_T)
        rho_l = np.asarray(rho_lower, dtype=complex)
        rho_u = np.asarray(rho_upper, dtype=complex)
    if not math.isfinite(B_T) or B_T < 0.0:
        raise ValidationError("magnetic_field_T must be finite and >= 0")
    if rho_l.shape != (system.n_lower, system.n_lower):
        raise ValidationError(
            f"rho_lower shape {rho_l.shape} incompatible with n_lower={system.n_lower}"
        )
    if rho_u.shape != (system.n_upper, system.n_upper):
        raise ValidationError(
            f"rho_upper shape {rho_u.shape} incompatible with n_upper={system.n_upper}"
        )
    for name, m in (("rho_lower", rho_l), ("rho_upper", rho_u)):
        if not np.all(np.isfinite(m)):
            raise ValidationError(f"{name} contains non-finite entries")
        herm = float(np.max(np.abs(m - m.conj().T)))
        if herm > 1e-8 * max(1.0, float(np.max(np.abs(m)))):
            raise ValidationError(f"{name} is not Hermitian (error {herm:.3e})")
    n_density = float(number_density_m3)
    if not math.isfinite(n_density) or n_density <= 0.0:
        raise ValidationError("number_density_m3 must be finite and > 0")
    nu = np.asarray(list(frequency_grid_hz), dtype=float).reshape(-1)
    if nu.size == 0 or not np.all(np.isfinite(nu)) or np.any(nu <= 0.0):
        raise ValidationError(
            "frequency_grid_hz must be finite, positive and non-empty"
        )
    if (
        not math.isfinite(coherence_weight_threshold)
        or coherence_weight_threshold < 0.0
    ):
        raise ValidationError("coherence_weight_threshold must be finite and >= 0")
    quant_frame = quantization_frame or Frame.world("quantization")
    if not isinstance(quant_frame, Frame):
        raise ValidationError("quantization_frame must be a Frame")
    obs_frame = _as_real_observer_frame(
        quantization_frame=quant_frame,
        observer_frame_object=observer_frame_object,
        line_of_sight_world=line_of_sight_world,
        north_hint_world=north_hint_world,
    )
    R_mag_to_obs = quant_frame.rotation_to(obs_frame)

    # Field-dressed basis and transformation.
    lower_d = _build_dressed_term(
        system, "lower", B_T, energies_cm_override=energies_cm_override
    )
    upper_d = _build_dressed_term(
        system, "upper", B_T, energies_cm_override=energies_cm_override
    )
    rho_l_t = lower_d.U.conj().T @ rho_l @ lower_d.U
    rho_u_t = upper_d.U.conj().T @ rho_u @ upper_d.U
    # Hermiticity safety for transformed matrices.
    rho_l_t = 0.5 * (rho_l_t + rho_l_t.conj().T)
    rho_u_t = 0.5 * (rho_u_t + rho_u_t.conj().T)

    # Actual hybrid dipole matrices in coupled basis and field-dressed basis.
    d_full_scaled, dipole_scales = _full_scaled_dipoles(system)
    d_mag: list[np.ndarray] = []
    for i in range(3):
        d_t = upper_d.U.conj().T @ d_full_scaled[i] @ lower_d.U
        d_mag.append(d_t)
    # Rotate each transition vector to observer sky frame: d_obs[alpha,beta,i].
    n_u = len(upper_d.states)
    n_l = len(lower_d.states)
    d_obs = np.zeros((n_u, n_l, 3), dtype=complex)
    for i in range(3):
        d_obs[:, :, i] = sum(R_mag_to_obs[i, j] * d_mag[j] for j in range(3))

    h = PLANCK_CONSTANT.value
    hbar = REDUCED_PLANCK_CONSTANT.value
    c = SPEED_OF_LIGHT.value
    eps0 = VACUUM_PERMITTIVITY.value
    energies_l = lower_d.energies_J
    energies_u = upper_d.energies_J
    nu_rest = np.zeros((n_u, n_l), dtype=float)
    for a in range(n_u):
        for b in range(n_l):
            de = float(energies_u[a] - energies_l[b])
            if de <= 0.0:
                raise ValidationError(
                    f"field-dressed transition energies non-positive at (a,b)=({a},{b}): {de}"
                )
            nu_rest[a, b] = de / h
    # Spontaneous decay rate of each field-dressed upper state from actual dipoles.
    A_field = np.zeros(n_u, dtype=float)
    for a in range(n_u):
        rate = 0.0
        for b in range(n_l):
            d_norm2 = float(
                np.sum(
                    np.abs(d_mag[0][a, b]) ** 2
                    + np.abs(d_mag[1][a, b]) ** 2
                    + np.abs(d_mag[2][a, b]) ** 2
                )
            )
            omega = 2.0 * math.pi * nu_rest[a, b]
            rate += omega**3 * d_norm2 / (3.0 * math.pi * eps0 * hbar * c**3)
        A_field[a] = float(rate)
    lower_decay_rate = line_profile.lower_natural_rate_s_inv

    N = nu.size
    emission = np.zeros((4, N), dtype=float)
    M_abs_complex = np.zeros((N, 2, 2), dtype=complex)
    M_stim_complex = np.zeros((N, 2, 2), dtype=complex)
    n_emission_terms = 0
    n_absorption_terms = 0
    n_stim_terms = 0
    max_rest_shift_hz = 0.0

    # --------------------------------------------------------- emission
    for a1 in range(n_u):
        for a2 in range(n_u):
            w_em = complex(rho_u_t[a1, a2])
            if abs(w_em) <= coherence_weight_threshold:
                continue
            # note: J_em weight is rho_u[a1,a2]
            upper_rate = 0.5 * (A_field[a1] + A_field[a2])
            for b in range(n_l):
                d1 = d_obs[a1, b, :2]
                d2 = d_obs[a2, b, :2]
                if np.linalg.norm(d1) == 0.0 or np.linalg.norm(d2) == 0.0:
                    continue
                nu_pair = 0.5 * (nu_rest[a1, b] + nu_rest[a2, b])
                prof = line_profile.profile_values(
                    nu,
                    nu_pair,
                    upper_decay_rate_s_inv=upper_rate,
                    lower_decay_rate_s_inv=lower_decay_rate,
                )
                prof_re = prof.real
                # J_em_ij = sum rho[a1,a2] D^*_{a1,i} D_{a2,j} Re(phi)
                Jpair = (w_em * np.outer(d1.conj(), d2))[None, :, :] * prof_re[
                    :, None, None
                ]
                omega = 2.0 * math.pi * nu_pair
                K_em = (
                    n_density
                    * (h * nu_pair)
                    * omega**3
                    / (8.0 * math.pi**2 * eps0 * hbar * c**3)
                )
                # [I,Q,U,V] pattern; accumulate real part (imag cancels pairs).
                emission[0] += K_em * (Jpair[:, 0, 0] + Jpair[:, 1, 1]).real
                emission[1] += K_em * (Jpair[:, 0, 0] - Jpair[:, 1, 1]).real
                emission[2] += K_em * (2.0 * Jpair[:, 0, 1].real)
                emission[3] += K_em * (2.0 * Jpair[:, 0, 1].imag)
                n_emission_terms += 1

    # --------------------------------------------------------- absorption
    for a in range(n_u):
        upper_rate = A_field[a]
        for b2 in range(n_l):  # row index beta2
            for b1 in range(n_l):  # column index beta1
                w_abs = complex(rho_l_t[b2, b1])
                if abs(w_abs) <= coherence_weight_threshold:
                    continue
                drow = d_obs[a, b2, :2]
                dcol = d_obs[a, b1, :2]
                if np.linalg.norm(drow) == 0.0 or np.linalg.norm(dcol) == 0.0:
                    continue
                nu_pair = 0.5 * (nu_rest[a, b2] + nu_rest[a, b1])
                max_rest_shift_hz = max(
                    max_rest_shift_hz,
                    abs(nu_rest[a, b2] - nu_rest[a, b1]),
                    abs(nu_rest[a, b2] - nu_pair),
                )
                prof = line_profile.profile_values(
                    nu,
                    nu_pair,
                    upper_decay_rate_s_inv=upper_rate,
                    lower_decay_rate_s_inv=lower_decay_rate,
                )
                C_abs = n_density * math.pi * nu_pair / (eps0 * hbar * c)
                pair_matrix = np.outer(drow, dcol.conj())
                M_abs_complex += (
                    (C_abs * w_abs) * prof[:, None, None] * pair_matrix[None, :, :]
                )
                n_absorption_terms += 1

    # ------------------------------------------------- stimulated emission
    for b in range(n_l):
        for a1 in range(n_u):
            for a2 in range(n_u):
                # M_stim_ij = sum rho_u[a2,a1] D_{a1,i} D^*_{a2,j} phi
                w_stim = complex(rho_u_t[a2, a1])
                if abs(w_stim) <= coherence_weight_threshold:
                    continue
                d1 = d_obs[a1, b, :2]
                d2 = d_obs[a2, b, :2]
                if np.linalg.norm(d1) == 0.0 or np.linalg.norm(d2) == 0.0:
                    continue
                nu_pair = 0.5 * (nu_rest[a1, b] + nu_rest[a2, b])
                max_rest_shift_hz = max(
                    max_rest_shift_hz,
                    abs(nu_rest[a1, b] - nu_rest[a2, b]),
                    abs(nu_rest[a1, b] - nu_pair),
                )
                upper_rate = 0.5 * (A_field[a1] + A_field[a2])
                prof = line_profile.profile_values(
                    nu,
                    nu_pair,
                    upper_decay_rate_s_inv=upper_rate,
                    lower_decay_rate_s_inv=lower_decay_rate,
                )
                C_abs = n_density * math.pi * nu_pair / (eps0 * hbar * c)
                pair_matrix = np.outer(d1, d2.conj())
                M_stim_complex += (
                    (C_abs * w_stim) * prof[:, None, None] * pair_matrix[None, :, :]
                )
                n_stim_terms += 1

    # Split Hermitian parts and map to Stokes/MO coefficients.
    M_abs_R, M_abs_I = _hermitian_parts(M_abs_complex)
    M_stim_R, M_stim_I = _hermitian_parts(M_stim_complex)
    eta_abs = _hermitian_stokes_coeffs(M_abs_R)
    eta_stim = _hermitian_stokes_coeffs(M_stim_R)
    eta_net = eta_abs - eta_stim
    rho_abs = -_hermitian_stokes_coeffs(M_abs_I)[1:, :]
    rho_stim = -_hermitian_stokes_coeffs(M_stim_I)[1:, :]
    rho_net = rho_abs - rho_stim

    K = None
    if compute_propagation_matrix:
        from .radiative_transfer import build_propagation_matrix

        K = build_propagation_matrix(
            eta_net[0],
            eta_net[1],
            eta_net[2],
            eta_net[3],
            rho_net[0],
            rho_net[1],
            rho_net[2],
        )

    wavelength_vac_nm = c / nu * 1.0e9
    trace_total = float(np.trace(rho_l).real + np.trace(rho_u).real)
    diagnostics = {
        "method": (
            "field-dressed eigenbasis transformation + direct density-matrix dipole "
            "response sums; line profiles from LineProfileSpec"
        ),
        "density_matrix_trace_total": trace_total,
        "density_matrix_hermiticity_error_lower": float(
            np.max(np.abs(rho_l - rho_l.conj().T))
        ),
        "density_matrix_hermiticity_error_upper": float(
            np.max(np.abs(rho_u - rho_u.conj().T))
        ),
        "number_of_frequency_points": int(N),
        "number_of_field_dressed_lower_states": int(n_l),
        "number_of_field_dressed_upper_states": int(n_u),
        "number_of_emission_pair_terms": int(n_emission_terms),
        "number_of_absorption_pair_terms": int(n_absorption_terms),
        "number_of_stimulated_emission_pair_terms": int(n_stim_terms),
        "upper_field_dressed_spontaneous_decay_rates_s-1": [float(v) for v in A_field],
        "upper_decay_rate_range_s-1": [float(min(A_field)), float(max(A_field))],
        "dipole_scales_C_m_by_J": {
            f"J={J:g}": float(v) for J, v in dipole_scales.items()
        },
        "coherence_profile_approximation": (
            "Off-diagonal field-dressed coherence pairs use a line profile centered at "
            "the mean of the two transition frequencies and the mean upper decay rate "
            "(explicit complete-redistribution multi-term approximation)."
        ),
        "coherence_weight_threshold": float(coherence_weight_threshold),
        "max_pair_rest_frequency_split_hz": float(max_rest_shift_hz),
        "dipole_matrix_element_convention": (
            "D_{alpha beta,i} = <upper alpha| d_i |lower beta> in observer sky basis; "
            "emission coherency uses D^* emitted-field amplitude; absorption response uses D."
        ),
        "emission_units": "W m^-3 Hz^-1 sr^-1",
        "eta_units": "m^-1",
        "rho_units": "m^-1",
        "absorption_meets_stimulated_emission": (
            "eta_net = eta_abs - eta_stim; rho_net = rho_abs - rho_stim"
        ),
        "propagation_matrix_convention": "EQ-065 / radiative_transfer.build_propagation_matrix",
        "profile_rest_frequency_spread_note": (
            "Pair prefactors are evaluated at the pair mean rest frequency; off-diagonal "
            "coherence pairs use the mean-frequency profile approximation documented above."
        ),
    }
    warnings: list[str] = []
    if abs(trace_total - 1.0) > 1e-6:
        warnings.append(
            f"density matrices trace is {trace_total:.6g}, not 1; coefficients scale with supplied density"
        )
    if trace_total <= 0.0:
        warnings.append(
            "density matrix trace is non-positive; emission/absorption may be unphysical"
        )
    if B_T > 0.0 and abs(B_T * 1e4) > 818.0:
        warnings.append(
            "B > ~818 G: field-dressed eigenstates include strong within-term Paschen-Back mixing; "
            "inter-term mixing/hyperfine remain omitted in the M2-A model."
        )
    assumptions = [
        "Electric-dipole approximation, non-relativistic LS within-term H_B; no inter-term/hyperfine/3He.",
        "Complete redistribution line profiles normalized in frequency; off-diagonal coherence pair mean-frequency approximation.",
        "No continuum, line overlap with other species, radiation transfer geometry or atmospheric/transit structure in the coefficient layer.",
        "Density matrix is taken from the density-matrix/magnetic solver or an explicitly supplied Hermitian density matrix; no new populations invented.",
        "Stokes convention EQ-063a and observer frame x cross y = k; propagation matrix EQ-065.",
    ]
    return PolarizedLineCoefficients(
        schema_version=POLARIZED_LINE_SCHEMA_VERSION,
        calculation_date=POLARIZED_LINE_CALCULATION_DATE,
        atomic_model_id=system.model_id,
        system_id=system.system_id,
        frequency_hz=nu.copy(),
        wavelength_vacuum_nm=wavelength_vac_nm,
        number_density_m3=n_density,
        magnetic_field_T=B_T,
        emission=emission,
        eta_abs=eta_abs,
        eta_stim=eta_stim,
        eta_net=eta_net,
        rho_abs=rho_abs,
        rho_stim=rho_stim,
        rho_net=rho_net,
        line_profile=line_profile.to_dict(),
        observer_frame={
            "name": obs_frame.name,
            "axes_columns_world": obs_frame.axes.tolist(),
            "z_axis_propagation_world": obs_frame.z_axis_world().tolist(),
            "x_axis_sky_reference_world": obs_frame.x_axis_world().tolist(),
            "stokes_convention": "EQ-063a",
        },
        quantization_frame={
            "name": quant_frame.name,
            "axes_columns_world": quant_frame.axes.tolist(),
        },
        diagnostics=diagnostics,
        assumptions=assumptions,
        warnings=warnings,
        missing_parameters={
            "lande_g_origin": "LS-derived g factors used in H_B; measured g MISSING",
            "a_ul_f_uncertainty": "MISSING quantitative uncertainty; nominal NIST values used",
            "collision_rates": "MISSING/incomplete; only explicitly supplied collision model in SEE affects density matrices",
            "inter_term_structure": "M2-A two-term model only; 3^3 terms/configurations/hyperfine omitted",
        },
        propagation_matrix=K,
    )
