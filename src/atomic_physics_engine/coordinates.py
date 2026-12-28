"""Coordinate conventions, reference frames and tensor rotations (radiation/SEE stage).

Conventions
-----------
* Frames are right-handed orthonormal bases.  The columns of ``Frame.axes`` are
  the frame basis vectors expressed in the global/world reference frame.
* For a vector with components ``v_s`` in frame *s* and ``v_t`` in frame *t*::

      v_t = R_st v_s,      R_st = axes_t.T @ axes_s.

  ``Frame.rotation_to(target)`` returns this matrix.  It is the passive
  coordinate change from the source frame to the target frame.
* Irreducible spherical tensor components use the angular functions of
  EQ-026.  For a rank-K tensor T^K_Q represented in a source frame, rotation
  to a target frame is::

      T_target[K, Q] = sum_{Q'} D^K_{Q Q'}(R_st) T_source[K, Q'],

  where D is fixed unambiguously by the polynomial identity
  ``T_Q(R n) = sum_{Q'} D_QQ'(R) T_Q'(n)``.  Thus D_{Q,0} for a beam along
  the source z axis equals T_Q of the beam direction in the target frame.
* Euler angles are the standard active z-y-z angles with
  ``R = Rz(alpha) @ Ry(beta) @ Rz(gamma)``.  No convention from HAZEL is
  assumed; HAZEL frame/sign mappings must be calibrated separately.

All angles are radians internally.  The module contains no physics constants
and is independent of the atomic-data layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import math
from typing import Any, Iterable

import numpy as np

from .errors import ValidationError


def _as_vec3(vector: Any, name: str = "vector") -> np.ndarray:
    arr = np.asarray(vector, dtype=float).reshape(-1)
    if arr.shape != (3,):
        raise ValidationError(f"{name} must have three Cartesian components")
    if not np.all(np.isfinite(arr)):
        raise ValidationError(f"{name} must be finite")
    return arr


def normalize_vector(vector: Any, name: str = "vector") -> np.ndarray:
    """Return a unit vector, rejecting zero or non-finite input."""
    arr = _as_vec3(vector, name)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm == 0.0:
        raise ValidationError(f"{name} must be a non-zero finite vector")
    return arr / norm


def cartesian_to_spherical(vector: Any) -> tuple[float, float, float]:
    """Return ``(r, theta, phi)`` with theta in [0, pi] and phi in (-pi, pi]."""
    arr = _as_vec3(vector)
    r = float(np.linalg.norm(arr))
    if r == 0.0:
        return 0.0, 0.0, 0.0
    theta = float(math.acos(max(-1.0, min(1.0, arr[2] / r))))
    phi = float(math.atan2(arr[1], arr[0]))
    return r, theta, phi


def spherical_to_cartesian(r: float, theta: float, phi: float) -> np.ndarray:
    """Convert spherical components (r, theta, phi) to Cartesian x,y,z."""
    st = math.sin(theta)
    return r * np.array(
        [st * math.cos(phi), st * math.sin(phi), math.cos(theta)], dtype=float
    )


def unit_vector_from_angles(theta: float, phi: float) -> np.ndarray:
    """Unit direction vector from polar angle theta and azimuth phi."""
    return spherical_to_cartesian(1.0, float(theta), float(phi))


def rotation_x(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rotation_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rotation_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rotation_matrix_zyz(alpha: float, beta: float, gamma: float) -> np.ndarray:
    """Active z-y-z rotation matrix Rz(alpha) @ Ry(beta) @ Rz(gamma)."""
    return rotation_z(alpha) @ rotation_y(beta) @ rotation_z(gamma)


def euler_zyz_from_rotation(R: np.ndarray) -> tuple[float, float, float]:
    """Extract active z-y-z Euler angles ``(alpha, beta, gamma)`` from R.

    Handles the gimbal-lock cases beta ~ 0 and beta ~ pi.  The returned angles
    reproduce the proper rotation matrix (orthonormal, det +1).
    """
    R = np.asarray(R, dtype=float)
    if R.shape != (3, 3) or not np.all(np.isfinite(R)):
        raise ValidationError("rotation matrix must be finite 3x3")
    cb = max(-1.0, min(1.0, float(R[2, 2])))
    beta = math.acos(cb)
    sb = math.sin(beta)
    eps = 1e-12
    if abs(sb) > eps:
        alpha = math.atan2(float(R[1, 2]), float(R[0, 2]))
        gamma = math.atan2(float(R[2, 1]), -float(R[2, 0]))
    elif cb > 0.0:  # beta ~ 0, only alpha + gamma is defined
        alpha = math.atan2(float(R[1, 0]), float(R[0, 0]))
        gamma = 0.0
    else:  # beta ~ pi
        alpha = math.atan2(float(-R[0, 1]), float(R[1, 1]))
        gamma = 0.0
    return float(alpha), float(beta), float(gamma)


@dataclass(frozen=True)
class Frame:
    """A named right-handed orthonormal reference frame.

    ``axes`` columns are the frame basis vectors expressed in the world frame.
    """

    name: str = "world"
    axes: np.ndarray = field(default_factory=lambda: np.eye(3))

    def __post_init__(self) -> None:
        arr = np.asarray(self.axes, dtype=float)
        if arr.shape != (3, 3):
            raise ValidationError("Frame.axes must be a 3x3 matrix")
        if not np.all(np.isfinite(arr)):
            raise ValidationError("Frame.axes must be finite")
        ortho = arr.T @ arr
        if not np.allclose(ortho, np.eye(3), atol=1e-10, rtol=0.0):
            raise ValidationError("Frame.axes must be orthonormal")
        det = float(np.linalg.det(arr))
        if not math.isclose(det, 1.0, rel_tol=0.0, abs_tol=1e-10):
            raise ValidationError(
                f"Frame.axes must be right-handed with determinant +1, got {det}"
            )
        arr = arr.copy()
        arr.setflags(write=False)
        object.__setattr__(self, "axes", arr)

    # ----------------------------------------------------------- constructors
    @classmethod
    def world(cls, name: str = "world") -> "Frame":
        return cls(name=name, axes=np.eye(3))

    @classmethod
    def from_basis(cls, name: str, x_axis: Any, y_axis: Any, z_axis: Any) -> "Frame":
        x = normalize_vector(x_axis, "x_axis")
        y = normalize_vector(y_axis, "y_axis")
        z = normalize_vector(z_axis, "z_axis")
        axes = np.column_stack([x, y, z])
        return cls(name=name, axes=axes)

    @classmethod
    def from_z_axis(
        cls,
        name: str,
        z_axis: Any,
        x_hint: Any = (1.0, 0.0, 0.0),
        *,
        x_hint_in_frame: "Frame | None" = None,
    ) -> "Frame":
        """Build a right-handed frame with z along ``z_axis``.

        ``z_axis`` is expressed in the world frame.  ``x_hint`` is projected
        orthogonal to z to define the x axis.  If the hint is parallel to z,
        a deterministic fallback axis is used and recorded by name only.
        """
        z = normalize_vector(z_axis, "z_axis")
        hint = np.asarray(x_hint, dtype=float).reshape(-1)
        if hint.shape != (3,) or not np.all(np.isfinite(hint)):
            raise ValidationError("x_hint must be a finite 3-vector")
        if x_hint_in_frame is not None:
            hint = x_hint_in_frame.axes @ hint
        x = hint - z * float(np.dot(z, hint))
        if np.linalg.norm(x) < 1e-10:
            for candidate in (
                np.array([0.0, 1.0, 0.0]),
                np.array([0.0, 0.0, 1.0]),
                np.array([1.0, 0.0, 0.0]),
            ):
                x = candidate - z * float(np.dot(z, candidate))
                if np.linalg.norm(x) > 1e-10:
                    break
        x = normalize_vector(x, "projected x_hint")
        y = normalize_vector(np.cross(z, x), "y_axis")
        return cls(name=name, axes=np.column_stack([x, y, z]))

    @classmethod
    def from_euler_zyz(
        cls, name: str, alpha: float, beta: float, gamma: float
    ) -> "Frame":
        """Frame whose local-to-world axes matrix equals Rz(a)Ry(b)Rz(g)."""
        return cls(name=name, axes=rotation_matrix_zyz(alpha, beta, gamma))

    # ------------------------------------------------------------- transforms
    def local_to_world(self, vector: Any) -> np.ndarray:
        arr = _as_vec3(vector)
        return self.axes @ arr

    def world_to_local(self, vector: Any) -> np.ndarray:
        arr = _as_vec3(vector)
        return self.axes.T @ arr

    def rotation_to(self, target: "Frame") -> np.ndarray:
        """Matrix R mapping vector components from self to target."""
        return target.axes.T @ self.axes

    def transform_vector_to(self, vector: Any, target: "Frame") -> np.ndarray:
        return self.rotation_to(target) @ _as_vec3(vector)

    def z_axis_world(self) -> np.ndarray:
        return self.axes[:, 2].copy()

    def x_axis_world(self) -> np.ndarray:
        return self.axes[:, 0].copy()

    def y_axis_world(self) -> np.ndarray:
        return self.axes[:, 1].copy()


def rotation_source_to_target(source: Frame, target: Frame) -> np.ndarray:
    return source.rotation_to(target)


def observer_frame(
    line_of_sight_world: Any,
    reference_north_world: Any = (0.0, 0.0, 1.0),
    name: str = "observer",
) -> Frame:
    """Build an observer sky frame for Stokes conventions.

    The observer frame z axis is the propagation direction ``k_hat`` toward the
    observer.  x is the sky reference direction (north hint) projected
    perpendicular to k, and y = k x x, so x x y = k, matching EQ-063a.
    """
    return Frame.from_z_axis(
        name=name,
        z_axis=line_of_sight_world,
        x_hint=reference_north_world,
    )


def angular_tensor_function(K: int, Q: int, directions: Any) -> np.ndarray:
    """Evaluate EQ-026 angular tensor T^K_Q(n) on unit Cartesian directions.

    Parameters
    ----------
    K:
        0, 1 or 2.
    Q:
        -K ... K.
    directions:
        Array-like with last dimension 3.  Directions are normalized only
        when their norm differs from one by more than 1e-12; a clear error is
        raised for zero vectors.
    """
    arr = np.asarray(directions, dtype=float)
    if arr.ndim == 0 or arr.shape[-1] != 3:
        raise ValidationError("directions must have shape (..., 3)")
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    if np.any(norms <= 0.0) or not np.all(np.isfinite(norms)):
        raise ValidationError("directions must be finite non-zero vectors")
    if not np.allclose(norms, 1.0, atol=1e-10, rtol=0.0):
        arr = arr / norms
    x = arr[..., 0]
    y = arr[..., 1]
    z = arr[..., 2]
    if K == 0 and Q == 0:
        return np.ones(arr.shape[:-1], dtype=float)
    if K == 1:
        if Q == 0:
            return z.astype(complex)
        if Q == 1:
            return -(x + 1j * y) / math.sqrt(2.0)
        if Q == -1:
            return (x - 1j * y) / math.sqrt(2.0)
    if K == 2:
        if Q == 0:
            return (3.0 * z * z - 1.0) / 2.0 + 0j
        if Q == 1:
            return -math.sqrt(1.5) * (x + 1j * y) * z
        if Q == -1:
            return math.sqrt(1.5) * (x - 1j * y) * z
        if Q == 2:
            return math.sqrt(3.0 / 8.0) * (x + 1j * y) ** 2
        if Q == -2:
            return math.sqrt(3.0 / 8.0) * (x - 1j * y) ** 2
    raise ValidationError(
        f"angular tensor component K={K}, Q={Q} is not implemented (K<=2 required)"
    )


def angular_tensor_vector(K: int, direction: Any) -> dict[int, complex]:
    """Return all Q components of T^K_Q for one unit direction."""
    if K not in (0, 1, 2):
        raise ValidationError("K must be 0, 1 or 2")
    d = np.asarray(direction, dtype=float).reshape(1, 3)
    vals = angular_tensor_function(K, 0, d)  # validates shape/norm
    out: dict[int, complex] = {}
    for Q in range(-K, K + 1):
        out[Q] = complex(np.asarray(angular_tensor_function(K, Q, d)).reshape(()))
    return out


# Deterministic, well-conditioned sample directions used to extract the Wigner
# rotation matrix from the polynomial identity T_Q(R n) = sum D_QQ' T_Q'(n).
_SAMPLE_DIRECTIONS = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.3, 0.7],
        [-0.8, 1.1, 1.7],
        [1.4, -0.9, 0.6],
        [0.5, 1.8, -1.2],
        [-1.3, -0.4, 1.9],
    ],
    dtype=float,
)
_SAMPLE_DIRECTIONS = _SAMPLE_DIRECTIONS / np.linalg.norm(
    _SAMPLE_DIRECTIONS, axis=1, keepdims=True
)


@lru_cache(maxsize=512)
def _tensor_rotation_matrix_cached(K: int, r_flat: tuple[float, ...]) -> np.ndarray:
    R = np.asarray(r_flat, dtype=float).reshape(3, 3)
    n_old = _SAMPLE_DIRECTIONS
    n_new = n_old @ R.T  # row-vector form of R n
    qs = list(range(-K, K + 1))
    A = np.column_stack(
        [np.asarray(angular_tensor_function(K, q, n_old)).reshape(-1) for q in qs]
    )
    B = np.column_stack(
        [np.asarray(angular_tensor_function(K, q, n_new)).reshape(-1) for q in qs]
    )
    # B = A @ D.T  -> D_QQ' maps old Q' to new Q
    DT, _, _, _ = np.linalg.lstsq(A, B, rcond=None)
    D = DT.T
    residual = float(np.max(np.abs(B - A @ DT)))
    if residual > 1e-10:
        raise ValidationError(
            f"failed to construct rank-{K} rotation matrix (residual {residual:.3e})"
        )
    # Enforce tiny numerical anti-Hermitian noise cleanly without hiding errors.
    if not np.allclose(D @ D.conj().T, np.eye(2 * K + 1), atol=1e-10):
        raise ValidationError(f"rank-{K} rotation matrix is not unitary")
    return D


def tensor_rotation_matrix(K: int, R: np.ndarray) -> np.ndarray:
    """Wigner rotation matrix for EQ-026 tensor components under ``v' = R v``.

    The returned matrix has indices ``[Q, Q']`` in the order
    ``Q = -K, ..., +K`` and satisfies
    ``T_Q(R n) = sum_Q' D[Q, Q'] T_Q'(n)``.
    """
    if K not in (0, 1, 2):
        raise ValidationError("tensor rotation implemented for K=0,1,2")
    R = np.asarray(R, dtype=float)
    if R.shape != (3, 3) or not np.all(np.isfinite(R)):
        raise ValidationError("R must be a finite 3x3 matrix")
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-10, rtol=0.0):
        raise ValidationError("R must be orthogonal")
    if not math.isclose(float(np.linalg.det(R)), 1.0, abs_tol=1e-10):
        raise ValidationError("R must be a proper rotation with det +1")
    rounded = tuple(float(v) for v in np.round(R, 13).ravel())
    D = _tensor_rotation_matrix_cached(K, rounded)
    # Re-evaluate with the unrounded R to avoid accumulating rounding from the
    # cache key; discrepancy is normally <1e-12.
    if not np.allclose(np.asarray(rounded).reshape(3, 3), R, atol=0.0, rtol=0.0):
        if np.max(np.abs(np.asarray(rounded).reshape(3, 3) - R)) > 5e-14:
            n_old = _SAMPLE_DIRECTIONS
            n_new = n_old @ R.T
            qs = list(range(-K, K + 1))
            A = np.column_stack(
                [
                    np.asarray(angular_tensor_function(K, q, n_old)).reshape(-1)
                    for q in qs
                ]
            )
            B = np.column_stack(
                [
                    np.asarray(angular_tensor_function(K, q, n_new)).reshape(-1)
                    for q in qs
                ]
            )
            DT, _, _, _ = np.linalg.lstsq(A, B, rcond=None)
            D = DT.T
    return np.asarray(D, dtype=complex).copy()


def rotate_spherical_tensor(
    components: dict[int, complex] | np.ndarray,
    K: int,
    R: np.ndarray,
) -> dict[int, complex] | np.ndarray:
    """Rotate rank-K spherical components under ``v' = R v``.

    Accepts either a dict keyed by Q or an array ordered Q=-K..K.  Values are
    complex; for rank-0 the input is returned unchanged.
    """
    D = tensor_rotation_matrix(K, R)
    qs = list(range(-K, K + 1))
    if isinstance(components, dict):
        if set(components) != set(qs):
            raise ValidationError(f"components must contain exactly Q={qs}")
        vec = np.array([complex(components[q]) for q in qs], dtype=complex)
        out = D @ vec
        return {q: complex(out[i]) for i, q in enumerate(qs)}
    vec = np.asarray(components, dtype=complex).reshape(-1)
    if vec.shape != (len(qs),):
        raise ValidationError(f"expected {len(qs)} components for K={K}")
    out = D @ vec
    return np.array([complex(v) for v in out], dtype=complex)


def rotate_cartesian_tensor(C: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Rotate a Cartesian 3x3 tensor (e.g. field coherency) by v' = R v."""
    C = np.asarray(C, dtype=complex)
    if C.shape != (3, 3):
        raise ValidationError("Cartesian tensor must be 3x3")
    return R @ C @ R.T


def rotate_stokes_basis(Q: float, U: float, chi: float) -> tuple[float, float]:
    """Rotate linear Stokes parameters for a sky-basis rotation by +chi.

    With e_x' = cos(chi) e_x + sin(chi) e_y and
    e_y' = -sin(chi) e_x + cos(chi) e_y (EQ-063a basis, x cross y = k):
        Q' =  Q cos(2 chi) + U sin(2 chi)
        U' = -Q sin(2 chi) + U cos(2 chi)
    V is unchanged.  This is a coordinate-basis rotation, not a physical
    rotation of the source; it is tested against explicit pure-E states.
    """
    c2 = math.cos(2.0 * chi)
    s2 = math.sin(2.0 * chi)
    return Q * c2 + U * s2, -Q * s2 + U * c2


def stokes_covariance_matrix(chi: float) -> np.ndarray:
    """4x4 Stokes-basis rotation in the order (I,Q,U,V)."""
    c2 = math.cos(2.0 * chi)
    s2 = math.sin(2.0 * chi)
    return np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, c2, s2, 0.0],
            [0.0, -s2, c2, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
