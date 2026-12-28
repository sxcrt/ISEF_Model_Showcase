"""Stokes-vector convention, polarized propagation matrix and slab transfer.

Conventions (EQ-063a/EQ-064/EQ-065):

* Stokes vector ``S = [I, Q, U, V]`` in a right-handed observer sky frame with
  propagation direction ``k`` toward the observer and ``e_x x e_y = k``:
  ``I=|E_x|^2+|E_y|^2``, ``Q=|E_x|^2-|E_y|^2``,
  ``U=2 Re(E_x E_y*)``, ``V=2 Im(E_x E_y*)`` under ``exp(-i omega t)``.
* Transfer along path length ``s`` increasing toward the observer:
  ``dS/ds = -K S + j``.
* Propagation matrix (units inverse length; all entries share the same units)::

      K = [[eta_I, eta_Q, eta_U, eta_V],
           [eta_Q, eta_I, rho_V, -rho_U],
           [eta_U, -rho_V, eta_I, rho_Q],
           [eta_V, rho_U, -rho_Q, eta_I]]

  ``eta`` is net absorption (absorption minus stimulated emission), including
  dichroism; ``rho_Q,U,V`` are magneto-optical/dispersion terms.  The
  absorptive block is symmetric and the magneto-optical block is antisymmetric.
* Homogeneous slab formal solution EQ-066a is evaluated with the exact
  augmented 5x5 matrix exponential per frequency; no invertibility of K is
  assumed.  No continuum, scattering or planetary geometry is inserted here.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy.linalg import expm

from .errors import ValidationError
from .coordinates import rotate_stokes_basis, observer_frame


STOKES_COLUMNS = ("I", "Q", "U", "V")
STOKES_UNIT_PHYSICAL = "W m^-2 Hz^-1 sr^-1"
STOKES_UNIT_NORMALIZED = "dimensionless relative intensity"


def stokes_convention_manifest() -> dict[str, Any]:
    return {
        "stokes_order": ["I", "Q", "U", "V"],
        "stokes_definition": (
            "EQ-063a: I=|Ex|^2+|Ey|^2, Q=|Ex|^2-|Ey|^2, U=2 Re(Ex Ey*), V=2 Im(Ex Ey*)"
        ),
        "time_dependence": "exp(-i omega t)",
        "observer_basis": (
            "right-handed sky frame: z = propagation direction k toward observer, "
            "x = projected reference/north direction, y = k x x, so e_x x e_y = k"
        ),
        "sign_notes": (
            "Q>0 linear parallel e_x; U>0 at +45 deg from e_x toward e_y; "
            "V>0 pure state E_y=-i E_x. No RCP/LCP label is attached."
        ),
        "transfer_equation": "dS/ds = -K S + j, s increasing toward observer",
        "propagation_matrix_pattern": [
            ["eta_I", "eta_Q", "eta_U", "eta_V"],
            ["eta_Q", "eta_I", "rho_V", "-rho_U"],
            ["eta_U", "-rho_V", "eta_I", "rho_Q"],
            ["eta_V", "rho_U", "-rho_Q", "eta_I"],
        ],
        "unit_note": (
            "eta and rho have identical inverse-length units; j has intensity "
            "per length; boundary and emergent Stokes share intensity units."
        ),
        "same_convention_everywhere": (
            "Internal atomic line coefficients, slab transfer and our synthesis "
            "output all use this convention. HAZEL outputs are not silently mapped; "
            "any comparison explicitly labels backend and frame/basis status."
        ),
    }


def build_propagation_matrix(
    eta_I: float | np.ndarray,
    eta_Q: float | np.ndarray,
    eta_U: float | np.ndarray,
    eta_V: float | np.ndarray,
    rho_Q: float | np.ndarray,
    rho_U: float | np.ndarray,
    rho_V: float | np.ndarray,
) -> np.ndarray:
    """Return EQ-065 propagation matrix; scalar inputs give shape (4,4).

    For array inputs of shape (N,), returns shape (N,4,4).
    """
    arrays = [
        np.asarray(x, dtype=float)
        for x in (eta_I, eta_Q, eta_U, eta_V, rho_Q, rho_U, rho_V)
    ]
    ndims = {a.ndim for a in arrays}
    if ndims == {0}:
        eI, eQ, eU, eV, rQ, rU, rV = (float(a) for a in arrays)
        for v in (eI, eQ, eU, eV, rQ, rU, rV):
            if not math.isfinite(v):
                raise ValidationError("propagation matrix entries must be finite")
        return np.array(
            [
                [eI, eQ, eU, eV],
                [eQ, eI, rV, -rU],
                [eU, -rV, eI, rQ],
                [eV, rU, -rQ, eI],
            ],
            dtype=float,
        )
    if ndims == {1} and len({a.shape for a in arrays}) == 1:
        N = arrays[0].size
        if any(not np.all(np.isfinite(a)) for a in arrays):
            raise ValidationError("propagation matrix entries must be finite")
        K = np.zeros((N, 4, 4), dtype=float)
        eI, eQ, eU, eV, rQ, rU, rV = arrays
        K[:, 0, 0] = eI
        K[:, 1, 1] = eI
        K[:, 2, 2] = eI
        K[:, 3, 3] = eI
        K[:, 0, 1] = eQ
        K[:, 1, 0] = eQ
        K[:, 0, 2] = eU
        K[:, 2, 0] = eU
        K[:, 0, 3] = eV
        K[:, 3, 0] = eV
        K[:, 1, 2] = rV
        K[:, 2, 1] = -rV
        K[:, 1, 3] = -rU
        K[:, 3, 1] = rU
        K[:, 2, 3] = rQ
        K[:, 3, 2] = -rQ
        return K
    raise ValidationError(
        "propagation matrix inputs must all be scalars or all be equal-length 1-D arrays"
    )


def check_propagation_matrix_structure(K: np.ndarray) -> dict[str, Any]:
    """Quantify EQ-065 structural properties of one or many K matrices."""
    K = np.asarray(K, dtype=float)
    if K.shape[-2:] != (4, 4):
        raise ValidationError("K must have trailing shape (4,4)")
    Kb = K.reshape(-1, 4, 4)
    if not np.all(np.isfinite(Kb)):
        raise ValidationError("K contains non-finite entries")
    diag = Kb[:, [0, 1, 2, 3], [0, 1, 2, 3]]
    diag_error = float(np.max(np.abs(diag - diag[:, :1]))) if diag.size else 0.0
    # Symmetry of the I <-> Q/U/V absorptive block (should be eta_Q,U,V on both sides).
    i_block_sym = float(np.max(np.abs(Kb[:, 0, 1:4] - Kb[:, 1:4, 0])))
    # Off-diagonal part of the lower-right Q,U,V block must be purely
    # antisymmetric (rho_Q,U,V only); its diagonal is eta_I handled above.
    lower_sym = 0.0
    for i in (1, 2, 3):
        for j in range(i + 1, 4):
            lower_sym = max(
                lower_sym,
                float(np.max(np.abs(0.5 * (Kb[:, i, j] + Kb[:, j, i])))),
            )
    # Reconstruct EQ-065 K from extracted coefficients and quantify residual.
    reconstructed = build_propagation_matrix(
        diag[:, 0],
        Kb[:, 0, 1],
        Kb[:, 0, 2],
        Kb[:, 0, 3],
        Kb[:, 2, 3],
        -Kb[:, 1, 3],
        Kb[:, 1, 2],
    )
    pattern_error = float(np.max(np.abs(Kb - reconstructed))) if Kb.size else 0.0
    scale = max(1.0, float(np.max(np.abs(Kb)))) if Kb.size else 1.0
    return {
        "shape": list(K.shape),
        "diagonal_mean_abs_error": diag_error,
        "i_polarization_block_symmetry_error": i_block_sym,
        "lower_right_symmetric_part_max_abs": lower_sym,
        "eq065_pattern_reconstruction_error": pattern_error,
        "absorptive_symmetric": bool(
            i_block_sym < 1e-12 * scale and diag_error < 1e-12 * scale
        ),
        "polarization_coupling_antisymmetric": bool(lower_sym < 1e-12 * scale),
        "matches_eq065_pattern": bool(pattern_error < 1e-12 * scale),
    }


def solve_homogeneous_slab(
    K: np.ndarray,
    emission: np.ndarray,
    *,
    length_m: float | np.ndarray,
    boundary: np.ndarray,
) -> dict[str, Any]:
    """Exact formal solution of EQ-064/EQ-066a for a homogeneous layer.

    Parameters
    ----------
    K:
        Propagation matrix shape (4,4) or (N,4,4), inverse length.
    emission:
        Emission vector j shape (4,) or (N,4) (intensity per length).
    length_m:
        Slab path length in metres (scalar or per-frequency length N).
    boundary:
        Incident Stokes vector shape (4,) or (N,4), same intensity units as
        emission/opacity ratio.

    Returns
    -------
    dict with emergent ``stokes`` (N,4), ``wavelength``-independent metadata,
    maximum/average optical depth diagnostics and convergence flags.
    """
    K_arr = np.asarray(K, dtype=float)
    if K_arr.ndim not in (2, 3) or K_arr.shape[-2:] != (4, 4):
        raise ValidationError("K must have shape (4,4) or (N,4,4)")
    scalar_K = K_arr.ndim == 2
    if scalar_K:
        K_arr = K_arr[None, :, :]
    N = K_arr.shape[0]
    j_arr = np.asarray(emission, dtype=float)
    if j_arr.ndim == 1:
        if j_arr.shape != (4,):
            raise ValidationError("emission vector must have length 4")
        j_arr = np.broadcast_to(j_arr, (N, 4)).copy()
    elif j_arr.ndim == 2 and j_arr.shape == (N, 4):
        j_arr = j_arr.copy()
    elif j_arr.ndim == 2 and j_arr.shape[1] == 4 and N == 1:
        j_arr = j_arr
        raise ValidationError("emission shape does not match K frequency count")
    else:
        raise ValidationError("emission must have shape (4,) or (N,4)")
    b_arr = np.asarray(boundary, dtype=float)
    if b_arr.ndim == 1:
        if b_arr.shape != (4,):
            raise ValidationError("boundary Stokes vector must have length 4")
        b_arr = np.broadcast_to(b_arr, (N, 4)).copy()
    elif b_arr.ndim == 2 and b_arr.shape == (N, 4):
        b_arr = b_arr.copy()
    else:
        raise ValidationError("boundary must have shape (4,) or (N,4)")
    L_arr = np.asarray(length_m, dtype=float)
    if L_arr.ndim == 0:
        if not math.isfinite(float(L_arr)) or float(L_arr) < 0.0:
            raise ValidationError("length_m must be finite and >= 0")
        L_arr = np.full(N, float(L_arr), dtype=float)
    elif L_arr.shape == (N,):
        if not np.all(np.isfinite(L_arr)) or np.any(L_arr < 0.0):
            raise ValidationError("length_m array must be finite and >= 0")
    else:
        raise ValidationError("length_m must be scalar or shape (N,)")
    if not (
        np.all(np.isfinite(K_arr))
        and np.all(np.isfinite(j_arr))
        and np.all(np.isfinite(b_arr))
    ):
        raise ValidationError("K, emission and boundary must be finite")

    out = np.zeros((N, 4), dtype=float)
    max_tau = 0.0
    max_norm_K_times_L = 0.0
    for i in range(N):
        Ki = K_arr[i]
        ji = j_arr[i]
        Li = float(L_arr[i])
        if Li == 0.0:
            out[i] = b_arr[i]
            continue
        aug = np.zeros((5, 5), dtype=float)
        aug[:4, :4] = -Ki
        aug[:4, 4] = ji
        M = expm(aug * Li)
        Si = M[:4, :4] @ b_arr[i] + M[:4, 4]
        if not np.all(np.isfinite(Si)):
            raise ValidationError(
                f"slab matrix exponential returned non-finite values at index {i}"
            )
        out[i] = Si
        # Scalar optical-depth diagnostics.
        max_tau = max(max_tau, abs(float(Ki[0, 0])) * Li)
        max_norm_K_times_L = max(
            max_norm_K_times_L, float(np.linalg.norm(Ki, ord="fro")) * Li
        )
    return {
        "stokes": out,
        "frequency_count": int(N),
        "method": "exact augmented 5x5 matrix exponential (scipy.linalg.expm) per frequency",
        "matrix_exponential_converged": True,
        "max_eta_I_optical_depth": float(max_tau),
        "max_frobenius_K_L": float(max_norm_K_times_L),
        "length_m": L_arr.tolist(),
        "note": (
            "Homogeneous single layer only; no continuum, scattering phase matrix "
            "or planetary/transit geometry is included."
        ),
    }


def solve_homogeneous_slab_relative_coefficients(
    eta_abs: np.ndarray,
    eta_stim: np.ndarray,
    rho: np.ndarray,
    emission: np.ndarray,
    *,
    boundary: np.ndarray,
    tau: float,
    use_stimulated_emission: bool = True,
    use_magneto_optical: bool = True,
) -> dict[str, Any]:
    """Formal solution using arbitrary-unit coefficients and relative tau.

    ``eta_abs``, ``eta_stim`` have shape (4,N) for [I,Q,U,V]; ``rho`` has
    shape (3,N) for [Q,U,V]; ``emission`` shape (4,N); ``boundary`` shape
    (4,N) or (4,).  Optical depth scaling follows the usual convention
    ``dtau = eta_I * tau / max(eta_I)``; this is a dimensionless relative
    transfer helper (for external-reference comparison), not a physical
    column-density calculation.  Sign/pattern uses EQ-065 exactly.
    """
    eta_abs = np.asarray(eta_abs, dtype=float)
    eta_stim = np.asarray(eta_stim, dtype=float)
    rho = np.asarray(rho, dtype=float)
    emission = np.asarray(emission, dtype=float)
    if eta_abs.ndim != 2 or eta_abs.shape[0] != 4:
        raise ValidationError("eta_abs must have shape (4,N)")
    N = eta_abs.shape[1]
    if eta_stim.shape != (4, N) or emission.shape != (4, N) or rho.shape != (3, N):
        raise ValidationError(
            "coefficient arrays must have shapes (4,N), (4,N), (3,N), (4,N)"
        )
    if not math.isfinite(float(tau)) or float(tau) < 0.0:
        raise ValidationError("tau must be finite and >= 0")
    eta = eta_abs - (eta_stim if use_stimulated_emission else 0.0)
    rho_eff = rho if use_magneto_optical else np.zeros_like(rho)
    eta_ref = float(np.max(eta[0]))
    if not math.isfinite(eta_ref) or eta_ref <= 0.0:
        raise ValidationError(
            "max eta_I must be positive for relative optical-depth scaling"
        )
    K_hat = (
        build_propagation_matrix(
            eta[0], eta[1], eta[2], eta[3], rho_eff[0], rho_eff[1], rho_eff[2]
        )
        / eta_ref
    )  # (N,4,4)
    j_hat = (emission / eta_ref).T  # (N,4)
    b = np.asarray(boundary, dtype=float)
    if b.ndim == 1:
        b = np.broadcast_to(b.reshape(4, 1), (4, N)).T
    elif b.ndim == 2 and b.shape == (4, N):
        b = b.T
    elif b.ndim == 2 and b.shape == (N, 4):
        pass
    else:
        raise ValidationError("boundary must be shape (4,), (4,N) or (N,4)")
    res = solve_homogeneous_slab(K_hat, j_hat, length_m=float(tau), boundary=b)
    res["relative_tau"] = float(tau)
    res["eta_reference_max"] = eta_ref
    res["note"] = (
        "Relative optical-depth scaling: K_eff=K/max(eta_I), length=tau; "
        "dimensionless optical depth, not a physical slab length."
    )
    return res


def rotate_stokes_profiles(
    Q: np.ndarray,
    U: np.ndarray,
    chi_rad: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate Q/U profiles by a sky-basis rotation using coordinates convention."""
    Q_arr = np.asarray(Q, dtype=float)
    U_arr = np.asarray(U, dtype=float)
    c2 = math.cos(2.0 * chi_rad)
    s2 = math.sin(2.0 * chi_rad)
    return Q_arr * c2 + U_arr * s2, -Q_arr * s2 + U_arr * c2


def linear_polarization_fraction(
    Q: np.ndarray, U: np.ndarray, I: np.ndarray
) -> np.ndarray:
    """Degree of linear polarization sqrt(Q^2+U^2)/I with safe zero-intensity handling."""
    num = np.hypot(np.asarray(Q, dtype=float), np.asarray(U, dtype=float))
    I_arr = np.asarray(I, dtype=float)
    safe_I = np.where(I_arr > 1e-300, I_arr, 1.0)
    ratio = num / safe_I
    return np.where(I_arr > 1e-300, ratio, np.nan)
