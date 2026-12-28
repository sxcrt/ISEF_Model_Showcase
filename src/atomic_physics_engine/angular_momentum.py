"""Angular-momentum algebra used by the density-matrix engine.

The Wigner 3j/6j conventions follow the standard Racah/Condon-Shortley
conventions.  The density-matrix tensor transform EQ-003/004 is tested
against explicit 3j orthogonality and round-trip identities in the test suite.
All angular momenta in the He I baseline are integer (J=0,1,2), but the
factorial helper accepts half-integers where the standard formulae are
well-defined with integer factorial arguments.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from .coordinates import (
    euler_zyz_from_rotation,
    rotation_x,
    rotation_y,
    rotation_z,
)
from .errors import ValidationError


def _factorial(value: float) -> float:
    """Factorial for non-negative integer arguments (including half-integer J sums)."""
    if value < -1e-10:
        raise ValueError(f"negative factorial argument {value}")
    nearest = round(value)
    if abs(value - nearest) > 1e-8:
        raise ValueError(f"factorial argument {value} is not an integer")
    return float(math.factorial(int(nearest)))


def _sign_pow(base: float, exponent: float) -> float:
    if abs(exponent - round(exponent)) > 1e-8:
        raise ValueError(f"sign exponent {exponent} is not an integer")
    return -1.0 if int(round(exponent)) % 2 else 1.0


def wigner_3j(
    j1: float, j2: float, j3: float, m1: float, m2: float, m3: float
) -> float:
    """Wigner 3j symbol (standard Racah formula, real)."""
    if abs(m1 + m2 + m3) > 1e-9:
        return 0.0
    if abs(j1 - j2) > j3 + 1e-9 or j3 > j1 + j2 + 1e-9:
        return 0.0
    for j, m in ((j1, m1), (j2, m2), (j3, m3)):
        if abs(m) > j + 1e-9:
            return 0.0
    # Reduce cancellation for small J by using exact factorials.
    z_min = max(0.0, j2 - j3 - m1, j1 - j3 + m2)
    z_max = min(j1 + j2 - j3, j1 - m1, j2 + m2)
    if z_min > z_max + 1e-9:
        return 0.0
    delta = math.sqrt(
        _factorial(j1 + j2 - j3)
        * _factorial(j1 - j2 + j3)
        * _factorial(-j1 + j2 + j3)
        / _factorial(j1 + j2 + j3 + 1.0)
    )
    pref_num = math.sqrt(
        _factorial(j1 + m1)
        * _factorial(j1 - m1)
        * _factorial(j2 + m2)
        * _factorial(j2 - m2)
        * _factorial(j3 + m3)
        * _factorial(j3 - m3)
    )
    total = 0.0
    for z_int in range(int(round(z_min)), int(round(z_max)) + 1):
        z = float(z_int)
        denom = (
            _factorial(z)
            * _factorial(j1 + j2 - j3 - z)
            * _factorial(j1 - m1 - z)
            * _factorial(j2 + m2 - z)
            * _factorial(j3 - j2 + m1 + z)
            * _factorial(j3 - j1 - m2 + z)
        )
        total += (-1.0 if z_int % 2 else 1.0) / denom
    return float(_sign_pow(1.0, j1 - j2 - m3) * delta * pref_num * total)


def wigner_6j(
    j1: float, j2: float, j3: float, j4: float, j5: float, j6: float
) -> float:
    """Wigner 6j symbol (standard Racah formula)."""

    def tri(a: float, b: float, c: float) -> float:
        if a + b < c - 1e-9 or a + c < b - 1e-9 or b + c < a - 1e-9:
            return 0.0
        return math.sqrt(
            _factorial(a + b - c)
            * _factorial(a - b + c)
            * _factorial(-a + b + c)
            / _factorial(a + b + c + 1.0)
        )

    d1 = tri(j1, j2, j3)
    d2 = tri(j1, j5, j6)
    d3 = tri(j4, j2, j6)
    d4 = tri(j4, j5, j3)
    if d1 == 0.0 or d2 == 0.0 or d3 == 0.0 or d4 == 0.0:
        return 0.0
    z_min = max(j1 + j2 + j3, j1 + j5 + j6, j4 + j2 + j6, j4 + j5 + j3)
    z_max = min(j1 + j2 + j4 + j5, j2 + j3 + j5 + j6, j3 + j1 + j6 + j4)
    if z_min > z_max + 1e-9:
        return 0.0
    total = 0.0
    for z_int in range(int(round(z_min)), int(round(z_max)) + 1):
        z = float(z_int)
        denom = (
            _factorial(z - j1 - j2 - j3)
            * _factorial(z - j1 - j5 - j6)
            * _factorial(z - j4 - j2 - j6)
            * _factorial(z - j4 - j5 - j3)
            * _factorial(j1 + j2 + j4 + j5 - z)
            * _factorial(j2 + j3 + j5 + j6 - z)
            * _factorial(j3 + j1 + j6 + j4 - z)
        )
        total += (-1.0 if z_int % 2 else 1.0) * _factorial(z + 1.0) / denom
    return float(d1 * d2 * d3 * d4 * total)


def clebsch_gordan(
    j1: float, m1: float, j2: float, m2: float, j3: float, m3: float
) -> float:
    """Clebsch-Gordan coefficient <j1 m1 j2 m2 | j3 m3>."""
    if abs(m1 + m2 - m3) > 1e-9:
        return 0.0
    if abs(j1 - j2) > j3 + 1e-9 or j3 > j1 + j2 + 1e-9:
        return 0.0
    return float(
        _sign_pow(1.0, j1 - j2 + m3)
        * math.sqrt(2.0 * j3 + 1.0)
        * wigner_3j(j1, j2, j3, m1, m2, -m3)
    )


def angular_momentum_operators(J: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Matrices of J_x, J_y, J_z in the |J M> basis ordered M=-J..J."""
    dim = int(round(2.0 * J + 1.0))
    if abs(dim - (2.0 * J + 1.0)) > 1e-9:
        raise ValidationError(f"J={J} does not give an integer dimension")
    m_values = np.array([-J + i for i in range(dim)], dtype=float)
    jz = np.diag(m_values).astype(complex)
    jp = np.zeros((dim, dim), dtype=complex)
    jm = np.zeros((dim, dim), dtype=complex)
    # J_+ |J M> = sqrt(J(J+1)-M(M+1)) |J M+1>
    for col, m in enumerate(m_values):
        if col + 1 < dim:
            val = math.sqrt(max(0.0, J * (J + 1.0) - m * (m + 1.0)))
            jp[col + 1, col] = val
        if col - 1 >= 0:
            val = math.sqrt(max(0.0, J * (J + 1.0) - m * (m - 1.0)))
            jm[col - 1, col] = val
    jx = 0.5 * (jp + jm)
    jy = (jp - jm) / (2.0j)
    return jx, jy, jz


def _unitary_exp_hermitian(generator: np.ndarray, angle: float) -> np.ndarray:
    """Compute exp(-i angle * generator) for a Hermitian matrix via eigh."""
    eigenvalues, eigenvectors = np.linalg.eigh(generator)
    phases = np.exp(-1j * angle * eigenvalues)
    return eigenvectors @ np.diag(phases) @ eigenvectors.conj().T


def spin_rotation_matrix(J: float, R: np.ndarray) -> np.ndarray:
    """Spin-J unitary representation of a proper rotation R (active frame view).

    Uses Euler z-y-z decomposition R = Rz(a)Ry(b)Rz(g) and
    U(R) = exp(-i a J_z) exp(-i b J_y) exp(-i g J_z).  With our tensor rotation
    convention, the density matrix of a rotated physical state transforms as
    rho' = U rho U^dagger (for the corresponding passive frame change in the
    tests this is checked explicitly against tensor rotation).
    """
    R = np.asarray(R, dtype=float)
    alpha, beta, gamma = euler_zyz_from_rotation(R)
    jx, jy, jz = angular_momentum_operators(J)
    ua = _unitary_exp_hermitian(jz, alpha)
    ub = _unitary_exp_hermitian(jy, beta)
    ug = _unitary_exp_hermitian(jz, gamma)
    return ua @ ub @ ug


def triangle_allowed(j1: float, j2: float, j3: float) -> bool:
    return abs(j1 - j2) <= j3 + 1e-9 and j3 <= j1 + j2 + 1e-9
