"""Tests for Wigner algebra and density-matrix/irreducible-tensor transforms."""

from __future__ import annotations

import math

import numpy as np
import pytest

from atomic_physics_engine.angular_momentum import (
    angular_momentum_operators,
    clebsch_gordan,
    wigner_3j,
    wigner_6j,
    spin_rotation_matrix,
)
from atomic_physics_engine.coordinates import rotation_matrix_zyz
from atomic_physics_engine.density_matrix import (
    allowed_tensor_ranks,
    check_hermitian_tensor_symmetry,
    density_matrix_from_tensors_same_level,
    density_tensors_same_level,
    hermitian_basis_matrices,
    hermiticity_error,
    min_eigenvalue_hermitian,
    pack_hermitian_block,
    unpack_hermitian_block,
)
from atomic_physics_engine.errors import ValidationError


def test_wigner_3j_known_values_selection_and_orthogonality():
    assert wigner_3j(1, 1, 0, 0, 0, 0) == pytest.approx(
        -1.0 / math.sqrt(3.0), abs=1e-14
    )
    assert wigner_3j(1, 1, 0, 1, 0, 0) == 0.0
    assert wigner_3j(0, 1, 1, 0, 0, 0) == pytest.approx(
        -1.0 / math.sqrt(3.0), abs=1e-14
    )
    # Orthogonality/line-strength identity sum_{m1,m2} (3j)^2 = 1/(2j3+1)
    for j1, j2, j3 in [(1, 1, 0), (1, 1, 1), (1, 1, 2), (2, 1, 2), (2, 2, 2)]:
        if not (abs(j1 - j2) <= j3 <= j1 + j2):
            continue
        for m3 in np.arange(-j3, j3 + 1):
            total = 0.0
            for m1 in np.arange(-j1, j1 + 1):
                m2 = -m1 - m3
                if abs(m2) <= j2:
                    total += wigner_3j(j1, j2, j3, m1, m2, m3) ** 2
            assert total == pytest.approx(1.0 / (2.0 * j3 + 1.0), abs=1e-12)
    # Symmetry under column permutation (even permutation + sign from sum).
    val = wigner_3j(2, 1, 2, 1, -1, 0)
    swapped = wigner_3j(1, 2, 2, -1, 1, 0)
    expected = (-1.0) ** (2 + 1 + 2) * val
    assert swapped == pytest.approx(expected, abs=1e-14)


def test_clebsch_gordan_normalization_and_wigner_6j_trivial():
    # For fixed j1,m1,j2,m2, sum over j3 of |CG|^2 = 1.
    j1, j2 = 1.0, 1.0
    for m1 in (-1.0, 0.0, 1.0):
        for m2 in (-1.0, 0.0, 1.0):
            total = 0.0
            for j3 in (0.0, 1.0, 2.0):
                if abs(m1 + m2) <= j3:
                    cg = clebsch_gordan(j1, m1, j2, m2, j3, m1 + m2)
                    total += cg * cg
            assert total == pytest.approx(1.0, abs=1e-12)
    assert wigner_6j(0, 0, 0, 0, 0, 0) == pytest.approx(1.0, abs=1e-14)
    assert wigner_6j(1, 1, 1, 1, 1, 1) == pytest.approx(1.0 / 6.0, abs=1e-13)
    assert wigner_6j(1, 1, 0, 0, 0, 1) == pytest.approx(1.0 / math.sqrt(3.0), abs=1e-13)


def test_angular_momentum_operators_and_spin_rotation():
    jx, jy, jz = angular_momentum_operators(1.0)
    comm = jx @ jy - jy @ jx - 1j * jz
    assert np.max(np.abs(comm)) < 1e-14
    R = rotation_matrix_zyz(0.2, 0.5, -0.3)
    U = spin_rotation_matrix(1.0, R)
    assert np.max(np.abs(U @ U.conj().T - np.eye(3))) < 1e-12
    # Rotation about z by alpha should multiply |J M> by exp(-i alpha M).
    Uz = spin_rotation_matrix(1.0, rotation_matrix_zyz(0.4, 0.0, 0.0))
    expected = np.diag(np.exp(-1j * 0.4 * np.array([-1.0, 0.0, 1.0])))
    assert np.max(np.abs(Uz - expected)) < 1e-12


@pytest.mark.parametrize("J", [0.0, 1.0, 2.0])
def test_tensor_roundtrip_hermiticity_trace_and_positivity(J):
    dim = int(round(2 * J + 1))
    rng = np.random.default_rng(100 + dim)
    A = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho = (A + A.conj().T) / 2.0
    rho = rho / np.trace(rho).real
    tensors = density_tensors_same_level(rho, J)
    reconstructed = density_matrix_from_tensors_same_level(tensors, J)
    assert np.max(np.abs(reconstructed - rho)) < 1e-12
    assert hermiticity_error(reconstructed) < 1e-12
    # EQ-006 trace relation.
    assert tensors[(0, 0)].real == pytest.approx(1.0 / math.sqrt(2 * J + 1), abs=1e-12)
    # EQ-005 Hermiticity relation for all tensor components.
    for K in allowed_tensor_ranks(J, J):
        for Q in range(-K, K + 1):
            phase = -1.0 if Q % 2 else 1.0
            assert tensors[(K, Q)] == pytest.approx(
                phase * np.conj(tensors[(K, -Q)]), abs=1e-12
            )
    assert check_hermitian_tensor_symmetry(tensors, J, J) < 1e-12
    # Packing/unpacking exact Hermitian inverse.
    packed = pack_hermitian_block(rho)
    assert np.max(np.abs(unpack_hermitian_block(packed, dim) - rho)) < 1e-14
    # Hermitian basis spans the packed coordinates correctly.
    basis = hermitian_basis_matrices(dim)
    assert len(basis) == dim * dim
    for k, B in enumerate(basis):
        assert hermiticity_error(B) < 1e-14
        vec = pack_hermitian_block(B)
        assert vec[k] == pytest.approx(1.0, abs=1e-14)
        assert np.count_nonzero(np.abs(vec) > 1e-14) == 1


def test_eq007_orientation_and_eq008_alignment_j1():
    # Orientation EQ-007
    rho = np.diag([0.2, 0.5, 0.3]).astype(complex)  # M=-1,0,+1
    t = density_tensors_same_level(rho, 1.0)
    expected_rho10 = math.sqrt(3.0 / (1.0 * 2.0 * 3.0)) * (
        -1.0 * 0.2 + 0.0 * 0.5 + 1.0 * 0.3
    )
    assert t[(1, 0)].real == pytest.approx(expected_rho10, abs=1e-12)
    # Alignment EQ-008
    expected_rho20 = (0.3 + 0.2 - 2.0 * 0.5) / math.sqrt(6.0)
    assert t[(2, 0)].real == pytest.approx(expected_rho20, abs=1e-12)
    # Off-diagonal Q components
    rho_off = np.zeros((3, 3), dtype=complex)
    rho_off[0, 2] = rho_off[2, 0] = 0.3  # rho_{-1,+1}
    assert density_tensors_same_level(rho_off, 1.0)[(2, -2)].real == pytest.approx(
        0.3, abs=1e-12
    )
    rho_off2 = np.zeros((3, 3), dtype=complex)
    rho_off2[1, 0] = rho_off2[0, 1] = 0.4  # rho_{0,-1}
    assert density_tensors_same_level(rho_off2, 1.0)[(2, 1)].real == pytest.approx(
        0.4 / math.sqrt(2.0), abs=1e-12
    )


def test_min_eigenvalue_and_validation_errors():
    assert min_eigenvalue_hermitian(np.eye(3) / 3.0) == pytest.approx(1.0 / 3.0)
    rho_bad = np.diag([1.2, -0.2, 0.0]).astype(complex)
    assert min_eigenvalue_hermitian(rho_bad) == pytest.approx(-0.2)
    with pytest.raises(ValidationError):
        density_tensors_same_level(np.eye(3), 2.0)
    with pytest.raises(ValidationError):
        allowed_tensor_ranks(0.5, 1.0)
    with pytest.raises(ValidationError):
        pack_hermitian_block(np.array([[1.0, 0.0], [0.0, 1.0 + 1e-3j]]))
