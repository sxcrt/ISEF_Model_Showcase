"""Density-matrix representation and irreducible statistical tensors.

Implements the EQ-003/EQ-004 transform in the explicit convention fixed in
scientific requirements:

    rho^K_Q(J,J') = sum_{M,M'} (-1)^(J-M) sqrt(2K+1)
                    ( J  J' K ; M  -M'  -Q ) <J M| rho |J' M'>

and its inverse.  The Hermiticity relation EQ-005, trace/K=0 relation EQ-006,
orientation EQ-007 and J=1 alignment formulas EQ-008 follow from this
transform and are covered by independent unit tests.  The module also
provides real Hermitian packing/unpacking for the linear SEE solver so that
Hermiticity is exact by construction.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

import numpy as np

from .angular_momentum import wigner_3j
from .errors import ValidationError


def allowed_tensor_ranks(J1: float, J2: float) -> list[int]:
    """Allowed integer tensor ranks K=|J1-J2|..J1+J2."""
    kmin = int(round(abs(J1 - J2)))
    kmax = int(round(J1 + J2))
    if abs(abs(J1 - J2) - kmin) > 1e-8 or abs(J1 + J2 - kmax) > 1e-8:
        raise ValidationError("baseline density-matrix tensors assume integer J")
    return list(range(kmin, kmax + 1))


def tensor_coefficient(
    J1: float, J2: float, K: int, Q: int, M1: float, M2: float
) -> float:
    """EQ-003 coefficient including the (-1)^(J-M) sqrt(2K+1) 3j factor."""
    return (
        (-1.0 if int(round(J1 - M1)) % 2 else 1.0)
        * math.sqrt(2.0 * K + 1.0)
        * wigner_3j(J1, J2, K, M1, -M2, -Q)
    )


def block_to_tensors(
    rho: np.ndarray,
    J1: float,
    J2: float,
    M1: Sequence[float],
    M2: Sequence[float],
    *,
    kmax: int | None = None,
) -> dict[tuple[int, int], complex]:
    """Compute rho^K_Q(J1,J2) from a matrix block indexed by M1 (rows), M2 (cols)."""
    rho = np.asarray(rho, dtype=complex)
    M1 = list(M1)
    M2 = list(M2)
    if rho.shape != (len(M1), len(M2)):
        raise ValidationError(
            f"rho block shape {rho.shape} does not match M lists {(len(M1), len(M2))}"
        )
    out: dict[tuple[int, int], complex] = {}
    ranks = allowed_tensor_ranks(J1, J2)
    if kmax is not None:
        ranks = [K for K in ranks if K <= kmax]
    for K in ranks:
        for Q in range(-K, K + 1):
            value = 0.0 + 0.0j
            for i, m1 in enumerate(M1):
                for j, m2 in enumerate(M2):
                    c = tensor_coefficient(J1, J2, K, Q, float(m1), float(m2))
                    if c != 0.0:
                        value += c * rho[i, j]
            if abs(value) < 1e-14 * max(1.0, float(np.max(np.abs(rho)))):
                value = 0.0 + 0.0j
            out[(K, Q)] = complex(value)
    return out


def tensors_to_block(
    tensors: dict[tuple[int, int], complex],
    J1: float,
    J2: float,
    M1: Sequence[float],
    M2: Sequence[float],
    *,
    kmax: int | None = None,
) -> np.ndarray:
    """Inverse EQ-004 transform from rho^K_Q(J1,J2) to a matrix block.

    This is the inverse when the complete tensor set for the pair is supplied;
    truncating kmax is an explicit approximation and does not reproduce the
    omitted matrix components.
    """
    M1 = list(M1)
    M2 = list(M2)
    rho = np.zeros((len(M1), len(M2)), dtype=complex)
    allowed = set()
    for K in allowed_tensor_ranks(J1, J2):
        if kmax is not None and K > kmax:
            continue
        for Q in range(-K, K + 1):
            allowed.add((K, Q))
    for (K, Q), value in tensors.items():
        if (K, Q) not in allowed:
            if kmax is not None and K > kmax:
                continue
            raise ValidationError(
                f"tensor component (K={K},Q={Q}) is not allowed for J1={J1},J2={J2}"
            )
        for i, m1 in enumerate(M1):
            for j, m2 in enumerate(M2):
                c = tensor_coefficient(J1, J2, K, Q, float(m1), float(m2))
                if c != 0.0:
                    rho[i, j] += c * complex(value)
    # Remove numerical noise below a very small threshold only if exactly real
    # symmetry would be expected; do not alter meaningful components.
    return rho


def density_tensors_same_level(
    rho: np.ndarray, J: float, *, kmax: int | None = None
) -> dict[tuple[int, int], complex]:
    """Tensors for a single J block with states ordered M=-J..J."""
    dim = int(round(2.0 * J + 1.0))
    rho = np.asarray(rho, dtype=complex)
    if rho.shape != (dim, dim):
        raise ValidationError(f"expected ({dim},{dim}) density matrix for J={J}")
    m_values = [-J + i for i in range(dim)]
    return block_to_tensors(rho, J, J, m_values, m_values, kmax=kmax)


def density_matrix_from_tensors_same_level(
    tensors: dict[tuple[int, int], complex],
    J: float,
    *,
    kmax: int | None = None,
) -> np.ndarray:
    dim = int(round(2.0 * J + 1.0))
    m_values = [-J + i for i in range(dim)]
    return tensors_to_block(tensors, J, J, m_values, m_values, kmax=kmax)


def hermiticity_error(rho: np.ndarray) -> float:
    rho = np.asarray(rho, dtype=complex)
    return float(np.linalg.norm(rho - rho.conj().T))


def min_eigenvalue_hermitian(rho: np.ndarray) -> float:
    rho = np.asarray(rho, dtype=complex)
    herm = 0.5 * (rho + rho.conj().T)
    return float(np.min(np.linalg.eigvalsh(herm)))


def check_hermitian_tensor_symmetry(
    tensors: dict[tuple[int, int], complex], J1: float, J2: float
) -> float:
    """Return max |rho^K_Q(J1,J2) - relation EQ-005| in the supplied set."""
    max_err = 0.0
    for (K, Q), val in tensors.items():
        if (K, -Q) not in tensors:
            continue
        phase = -1.0 if int(round(J1 - J2 - Q)) % 2 else 1.0
        expected = phase * np.conj(tensors[(K, -Q)])
        max_err = max(max_err, abs(val - expected))
    return float(max_err)


def pack_hermitian_block(rho: np.ndarray) -> np.ndarray:
    """Pack a Hermitian dxd matrix into d^2 real coordinates.

    Layout: diagonal entries first (real parts), then for each i<j the real
    part of rho_ij followed by the imaginary part.  Unpacking is an exact
    inverse for Hermitian matrices.
    """
    rho = np.asarray(rho, dtype=complex)
    if rho.ndim != 2 or rho.shape[0] != rho.shape[1]:
        raise ValidationError("rho must be a square matrix")
    d = rho.shape[0]
    out: list[float] = []
    for i in range(d):
        entry = rho[i, i]
        if abs(entry.imag) > 1e-10 * max(1.0, abs(entry)):
            raise ValidationError("Hermitian diagonal elements must be real")
        out.append(float(entry.real))
    for i in range(d):
        for j in range(i + 1, d):
            out.append(float(rho[i, j].real))
            out.append(float(rho[i, j].imag))
    return np.asarray(out, dtype=float)


def unpack_hermitian_block(x: Sequence[float], d: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    expected = d * d
    if x.shape != (expected,):
        raise ValidationError(f"expected {expected} real entries for d={d}")
    rho = np.zeros((d, d), dtype=complex)
    idx = 0
    for i in range(d):
        rho[i, i] = x[idx]
        idx += 1
    for i in range(d):
        for j in range(i + 1, d):
            re = x[idx]
            im = x[idx + 1]
            idx += 2
            rho[i, j] = re + 1j * im
            rho[j, i] = re - 1j * im
    return rho


def hermitian_basis_matrices(d: int) -> list[np.ndarray]:
    """Orthogonal Hermitian basis corresponding to pack_hermitian_block."""
    basis: list[np.ndarray] = []
    for i in range(d):
        B = np.zeros((d, d), dtype=complex)
        B[i, i] = 1.0
        basis.append(B)
    for i in range(d):
        for j in range(i + 1, d):
            B1 = np.zeros((d, d), dtype=complex)
            B1[i, j] = B1[j, i] = 1.0
            B2 = np.zeros((d, d), dtype=complex)
            B2[i, j] = 1j
            B2[j, i] = -1j
            basis.extend([B1, B2])
    return basis


def trace_of_hermitian_vector(d: int) -> np.ndarray:
    """Linear trace functional on the packed d^2 real coordinates."""
    coeff = np.zeros(d * d, dtype=float)
    coeff[:d] = 1.0
    return coeff
