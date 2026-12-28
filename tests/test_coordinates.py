"""Independent tests for frames, rotations, Wigner tensors and Stokes basis."""

from __future__ import annotations

import math

import numpy as np
import pytest

from atomic_physics_engine.coordinates import (
    Frame,
    angular_tensor_function,
    cartesian_to_spherical,
    euler_zyz_from_rotation,
    normalize_vector,
    observer_frame,
    rotate_cartesian_tensor,
    rotate_spherical_tensor,
    rotate_stokes_basis,
    rotation_matrix_zyz,
    rotation_source_to_target,
    spherical_to_cartesian,
    stokes_covariance_matrix,
    tensor_rotation_matrix,
)
from atomic_physics_engine.errors import ValidationError


def test_cartesian_spherical_roundtrip_and_normalize():
    rng = np.random.default_rng(7)
    for _ in range(10):
        v = normalize_vector(rng.normal(size=3))
        r, th, ph = cartesian_to_spherical(v)
        v2 = spherical_to_cartesian(r, th, ph)
        assert np.max(np.abs(v - v2)) < 1e-14
        assert r == pytest.approx(1.0)
    with pytest.raises(ValidationError):
        normalize_vector([0.0, 0.0, 0.0])


def test_frame_orthonormality_handedness_and_vector_roundtrip():
    with pytest.raises(ValidationError):
        Frame("bad", np.diag([1.0, 1.0, -1.0]))
    with pytest.raises(ValidationError):
        Frame("bad", 2.0 * np.eye(3))
    F1 = Frame.from_euler_zyz("f1", 0.3, 0.8, -0.4)
    F2 = Frame.from_z_axis("f2", [1.0, 2.0, 3.0], x_hint=[0.0, 1.0, 0.0])
    v1 = np.array([0.2, -0.5, 0.9])
    v_world = F1.local_to_world(v1)
    assert np.max(np.abs(F1.world_to_local(v_world) - v1)) < 1e-14
    R12 = F1.rotation_to(F2)
    assert np.max(np.abs(R12.T @ R12 - np.eye(3))) < 1e-13
    assert np.linalg.det(R12) == pytest.approx(1.0, abs=1e-13)
    v2 = F1.transform_vector_to(v1, F2)
    assert np.max(np.abs(F2.local_to_world(v2) - v_world)) < 1e-13
    assert np.max(np.abs(F2.transform_vector_to(v2, F1) - v1)) < 1e-13
    assert np.max(np.abs(rotation_source_to_target(F1, F2) - R12)) < 1e-15
    # z axis of from_z_axis is the requested direction.
    z_world = F2.z_axis_world()
    assert np.max(np.abs(z_world - normalize_vector([1.0, 2.0, 3.0]))) < 1e-14
    assert abs(float(np.dot(F2.x_axis_world(), z_world))) < 1e-14
    assert np.max(np.abs(F2.axes.T @ F2.axes - np.eye(3))) < 1e-14


def test_parallel_x_hint_fallback_and_observer_frame():
    F = Frame.from_z_axis("z", [0.0, 0.0, 1.0], x_hint=[0.0, 0.0, 1.0])
    assert np.max(np.abs(F.axes.T @ F.axes - np.eye(3))) < 1e-14
    k = normalize_vector([0.2, 0.3, 0.9])
    north = np.array([0.0, 0.0, 1.0])
    obs = observer_frame(k, north)
    assert np.max(np.abs(obs.z_axis_world() - k)) < 1e-14
    # x x y = z (EQ-063a basis)
    x, y, z = obs.axes[:, 0], obs.axes[:, 1], obs.axes[:, 2]
    assert np.max(np.abs(np.cross(x, y) - z)) < 1e-14
    assert abs(float(np.dot(x, k))) < 1e-14
    assert abs(float(np.dot(y, k))) < 1e-14


def test_euler_zyz_roundtrip_and_composition():
    for angles in [
        (0.3, 0.7, -0.2),
        (0.1, 0.0, 0.4),
        (0.5, math.pi, 0.2),
        (-1.2, 1.9, 0.8),
    ]:
        R = rotation_matrix_zyz(*angles)
        a, b, g = euler_zyz_from_rotation(R)
        R2 = rotation_matrix_zyz(a, b, g)
        assert np.max(np.abs(R - R2)) < 1e-12
    R1 = rotation_matrix_zyz(0.2, 0.4, -0.1)
    R2 = rotation_matrix_zyz(-0.5, 1.1, 0.3)
    F0 = Frame.world()
    F1 = Frame("f1", R1)
    F2 = Frame("f2", R2 @ R1)
    assert np.max(np.abs(F0.rotation_to(F2) - F2.rotation_to(F0).T)) < 1e-13
    # Composition of passive rotations: source->t -> target
    R_total = F1.rotation_to(F2) @ F0.rotation_to(F1)
    assert np.max(np.abs(R_total - F0.rotation_to(F2))) < 1e-13


@pytest.mark.parametrize("K", [1, 2])
def test_tensor_rotation_reproduces_angular_tensors_and_composes(K):
    R = rotation_matrix_zyz(0.37, 0.82, -0.41)
    D = tensor_rotation_matrix(K, R)
    assert np.max(np.abs(D @ D.conj().T - np.eye(2 * K + 1))) < 1e-12
    rng = np.random.default_rng(20 + K)
    qs = list(range(-K, K + 1))
    for _ in range(8):
        n = normalize_vector(rng.normal(size=3))
        n2 = R @ n
        for iq, Q in enumerate(qs):
            lhs = complex(angular_tensor_function(K, Q, n2).reshape(()))
            rhs = sum(
                D[iq, jq] * complex(angular_tensor_function(K, qs[jq], n).reshape(()))
                for jq in range(len(qs))
            )
            assert abs(lhs - rhs) < 1e-11
    R2 = rotation_matrix_zyz(-0.2, 1.3, 0.6)
    D1 = tensor_rotation_matrix(K, R)
    D2 = tensor_rotation_matrix(K, R2)
    D12 = tensor_rotation_matrix(K, R2 @ R)
    assert np.max(np.abs(D12 - D2 @ D1)) < 1e-10
    # dict/array API
    vec = rng.normal(size=2 * K + 1) + 1j * rng.normal(size=2 * K + 1)
    dct = {q: vec[i] for i, q in enumerate(qs)}
    out_dict = rotate_spherical_tensor(dct, K, R)
    out_arr = rotate_spherical_tensor(vec, K, R)
    assert all(out_dict[q] == pytest.approx(out_arr[i]) for i, q in enumerate(qs))


def test_tensor_rotation_beam_z_axis_and_cartesian_rotation():
    R = rotation_matrix_zyz(0.4, 1.1, -0.3)
    n = R @ np.array([0.0, 0.0, 1.0])
    for K in (1, 2):
        D = tensor_rotation_matrix(K, R)
        for Q in range(-K, K + 1):
            # Beam tensor in old frame has only Q'=0 component = 1.
            got = D[Q + K, K]
            expected = complex(angular_tensor_function(K, Q, n[None, :]).reshape(()))
            assert got == pytest.approx(expected, abs=1e-12)
    C = np.diag([1.0, 2.0, 3.0]) + 0.2j * np.array([[0, 1, 0], [-1, 0, 2], [0, -2, 0]])
    C2 = rotate_cartesian_tensor(C, R)
    assert np.max(np.abs(C2 - R @ C @ R.T)) < 1e-14
    with pytest.raises(ValidationError):
        tensor_rotation_matrix(3, R)
    with pytest.raises(ValidationError):
        tensor_rotation_matrix(2, -R)


def test_stokes_basis_rotation_matches_explicit_e_field():
    chi = 0.37
    # Several pure and mixed E-field states in EQ-063a convention.
    for Ex, Ey in [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 1j), (0.3, -0.7j)]:
        I = abs(Ex) ** 2 + abs(Ey) ** 2
        Q = abs(Ex) ** 2 - abs(Ey) ** 2
        U = 2.0 * (Ex * np.conj(Ey)).real
        V = 2.0 * (Ex * np.conj(Ey)).imag
        # New basis e_x' = cos chi e_x + sin chi e_y,
        #           e_y' = -sin chi e_x + cos chi e_y.
        Ex2 = math.cos(chi) * Ex + math.sin(chi) * Ey
        Ey2 = -math.sin(chi) * Ex + math.cos(chi) * Ey
        Q2_expected = abs(Ex2) ** 2 - abs(Ey2) ** 2
        U2_expected = 2.0 * (Ex2 * np.conj(Ey2)).real
        V2_expected = 2.0 * (Ex2 * np.conj(Ey2)).imag
        Q2, U2 = rotate_stokes_basis(Q, U, chi)
        assert Q2 == pytest.approx(Q2_expected, abs=1e-13)
        assert U2 == pytest.approx(U2_expected, abs=1e-13)
        assert V == pytest.approx(V2_expected, abs=1e-13)
        assert I == pytest.approx(abs(Ex2) ** 2 + abs(Ey2) ** 2, abs=1e-13)
        vec = stokes_covariance_matrix(chi) @ np.array([I, Q, U, V])
        assert vec == pytest.approx([I, Q2, U2, V], abs=1e-13)
    with pytest.raises(ValidationError):
        angular_tensor_function(3, 0, np.array([1.0, 0.0, 0.0]))
