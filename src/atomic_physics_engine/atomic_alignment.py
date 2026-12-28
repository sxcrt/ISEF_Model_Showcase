"""High-level atomic-alignment API and analytic reference diagnostics (radiation/SEE stage).

This module ties together the radiation field, density-matrix representation
and SEE solver.  It also contains independent analytic reference helpers:

* Oklopčić et al. (2020) fast-precession lower-level populations EQ-016;
* single-coherence Hanle steady-state factor EQ-043 and critical field EQ-045;
* Larmor frequency EQ-040 (via the registered CODATA constants).

These analytic formulas are diagnostics/validation references only; the full
multi-level density-matrix SEE solution is normative for the engine.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np

from .atomic_system import HeIAtomicSystem
from .constants import BOHR_MAGNETON, REDUCED_PLANCK_CONSTANT
from .coordinates import Frame
from .errors import AtomicAlignmentError, ValidationError
from .radiation_field import RadiationField, RadiationTensors
from .statistical_equilibrium import (
    SEESolverSettings,
    StatisticalEquilibriumResult,
    solve_statistical_equilibrium,
)
from .units import tesla_to_gauss


def compute_atomic_alignment(
    radiation: RadiationField,
    *,
    atomic_system: HeIAtomicSystem | None = None,
    magnetic_field_T: Iterable[float] = (0.0, 0.0, 0.0),
    magnetic_field_frame: Frame | None = None,
    quantization_frame: Frame | None = None,
    settings: SEESolverSettings | None = None,
    collision_model: Any | None = None,
) -> StatisticalEquilibriumResult:
    """Compute the full density-matrix/alignment state for He I 10830.

    This is the main public entry point for radiation/SEE stage.  It returns a
    ``StatisticalEquilibriumResult`` containing the density matrices, all
    stored irreducible tensor components rho^K_Q(J,J'), populations,
    alignment/orientation diagnostics, solver diagnostics, radiation manifest,
    assumptions, missing-parameter dependencies and uncertainty metadata.
    """
    return solve_statistical_equilibrium(
        radiation,
        atomic_system=atomic_system,
        magnetic_field_T=magnetic_field_T,
        magnetic_field_frame=magnetic_field_frame,
        quantization_frame=quantization_frame,
        settings=settings,
        collision_model=collision_model,
    )


def o20_lower_populations(theta_star_rad: float | np.ndarray) -> dict[str, Any]:
    """Oklopčić et al. (2020) EQ-016 lower-level populations.

    Returns populations for M=+1 (equal M=-1) and M=0.  Valid only in the
    fast-precession saturated lower-level regime with upper-level Hanle and
    coherences neglected.  At cos(2 theta) = -1/3 (magic angle) all three
    sublevels are 1/3.
    """
    th = np.asarray(theta_star_rad, dtype=float)
    if not np.all(np.isfinite(th)):
        raise ValidationError("theta_star_rad must be finite")
    c2 = np.cos(2.0 * th)
    denom1 = 100.0 - 12.0 * c2
    denom0 = 50.0 - 6.0 * c2
    if np.any(denom1 == 0.0) or np.any(denom0 == 0.0):
        raise ValidationError("theta_star gives singular analytic denominator")
    rho_pm1 = (35.0 + c2) / denom1
    rho_0 = (15.0 - 7.0 * c2) / denom0
    if np.ndim(theta_star_rad) == 0:
        return {
            "M=+1": float(rho_pm1),
            "M=-1": float(rho_pm1),
            "M=0": float(rho_0),
            "trace": float(2.0 * rho_pm1 + rho_0),
            "theta_star_rad": float(th),
            "cos_2theta": float(c2),
        }
    return {
        "M=+1": np.asarray(rho_pm1),
        "M=-1": np.asarray(rho_pm1),
        "M=0": np.asarray(rho_0),
        "trace": np.asarray(2.0 * rho_pm1 + rho_0),
        "theta_star_rad": th,
        "cos_2theta": c2,
    }


def compare_lower_populations_to_o20(
    result: StatisticalEquilibriumResult,
    theta_star_rad: float,
    *,
    trace_normalize_lower: bool = True,
) -> dict[str, Any]:
    """Compare a solved result's lower populations with EQ-016 analytic values."""
    analytic = o20_lower_populations(theta_star_rad)
    pops = result.lower_normalized_populations()
    actual = {
        "M=+1": float(pops["M=+1"]),
        "M=-1": float(pops["M=-1"]),
        "M=0": float(pops["M=+0"]),
    }
    diffs = {key: float(actual[key] - analytic[key]) for key in ("M=+1", "M=-1", "M=0")}
    return {
        "theta_star_rad": float(theta_star_rad),
        "actual_populations": actual,
        "analytic_E016_populations": {
            "M=+1": analytic["M=+1"],
            "M=-1": analytic["M=-1"],
            "M=0": analytic["M=0"],
        },
        "differences": diffs,
        "max_abs_difference": float(max(abs(v) for v in diffs.values())),
        "note": (
            "EQ-016 is an idealized fast-precession lower-level reference; the "
            "full M2-A SEE includes finite-B upper-level physics, coherences and "
            "fine-structure coupling, so residual differences are expected."
        ),
    }


def larmor_omega_rad_s(field_T: float) -> float:
    """Larmor angular frequency omega_L = mu_B B / hbar (EQ-040), rad s^-1."""
    B = float(field_T)
    if not math.isfinite(B):
        raise ValidationError("field_T must be finite")
    return float(BOHR_MAGNETON.value * B / REDUCED_PLANCK_CONSTANT.value)


def hanle_steady_state_factor(
    K: int,
    Q: int,
    g_J: float,
    effective_relaxation_rate_s_inv: float,
    field_T: float,
) -> complex:
    """Single-coherence steady-state Hanle factor EQ-043.

    H_{KQ}(B) = 1 / (1 + i Q g_J omega_L / Gamma_eff), with omega_L=mu_B B/hbar.
    Returns 1 at B=0.  This is a diagnostic/single-coherence reference, not a
    replacement for the full SEE solution.
    """
    if K < 0 or abs(Q) > K:
        raise ValidationError("require K>=0 and |Q|<=K")
    gamma = float(effective_relaxation_rate_s_inv)
    if not math.isfinite(gamma) or gamma <= 0.0:
        raise ValidationError("effective_relaxation_rate_s_inv must be > 0")
    omega_q = float(Q) * float(g_J) * larmor_omega_rad_s(field_T)
    return complex(1.0 / (1.0 + 1j * omega_q / gamma))


def hanle_critical_field_T(
    K: int,
    Q: int,
    g_J: float,
    effective_relaxation_rate_s_inv: float,
) -> float:
    """Critical Hanle field EQ-045 in tesla for specified K,Q,g_J,Gamma_eff."""
    if K < 0 or Q == 0 or abs(Q) > K:
        raise ValidationError(
            "critical field requires 0<|Q|<=K; Q=0 has no linear Zeeman dephasing"
        )
    gamma = float(effective_relaxation_rate_s_inv)
    if not math.isfinite(gamma) or gamma <= 0.0:
        raise ValidationError("effective_relaxation_rate_s_inv must be > 0")
    denom = (
        abs(int(Q))
        * abs(float(g_J))
        * (BOHR_MAGNETON.value / REDUCED_PLANCK_CONSTANT.value)
    )
    if denom == 0.0:
        raise ValidationError("g_J and Q must not vanish")
    return float(gamma / denom)


def hanle_critical_field_G(
    K: int, Q: int, g_J: float, effective_relaxation_rate_s_inv: float
) -> float:
    return float(
        tesla_to_gauss(
            hanle_critical_field_T(K, Q, g_J, effective_relaxation_rate_s_inv)
        )
    )


def radiation_anisotropy_summary(tensors: RadiationTensors) -> dict[str, Any]:
    """Small machine-readable radiation anisotropy/alignment input summary."""
    return {
        "frame": tensors.frame.name,
        "frequency_hz": float(tensors.frequency_hz),
        "J00_W_m-2_Hz-1_sr-1": tensors.mean_intensity_J00,
        "nbar": tensors.nbar,
        "J20_over_J00": tensors.anisotropy_ratio,
        "is_axisymmetric_about_frame_z": tensors.is_axisymmetric_about_z(),
        "hermiticity_error_relative": tensors.hermiticity_error(),
    }


def alignment_component_table(
    result: StatisticalEquilibriumResult,
    *,
    min_abs: float = 0.0,
) -> list[dict[str, Any]]:
    """Flat list of density tensor components with terms/J/K/Q and abs values."""
    if min_abs < 0.0:
        raise ValidationError("min_abs must be >= 0")
    rows = []
    for (term, J1, J2, K, Q), val in sorted(result.tensors.items()):
        if abs(val) >= min_abs:
            rows.append(
                {
                    "term": term,
                    "J": float(J1),
                    "Jp": float(J2),
                    "K": int(K),
                    "Q": int(Q),
                    "real": float(val.real),
                    "imag": float(val.imag),
                    "abs": float(abs(val)),
                }
            )
    return rows
