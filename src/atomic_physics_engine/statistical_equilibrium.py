"""Density-matrix statistical-equilibrium (SEE) solver (radiation/SEE stage).

Solves the steady-state master equation for the baseline He I 10830 M2-A
two-term atom (2^3S J=1 and 2^3P J=0,1,2) in the full Hermitian density-matrix
representation, retaining all allowed magnetic-sublevel populations and
coherences including upper-term J-J' coherences.  The real linear system has
dimension 3^2 + 9^2 = 90 and is obtained by packing both Hermitian blocks into
real coordinates; one redundant equation is replaced by the unit-trace
constraint.  The default direct LU solve is appropriate for this small dense
linear system; condition number, rank estimate, residual, trace error,
Hermiticity and minimum eigenvalue are always reported and failures raise
structured exceptions with diagnostics.

Physical content (all explicitly recorded in the result manifest):

* static Hamiltonian H_atom + H_B within each term, with exact LS
  Paschen-Back mixing (EQ-017/EQ-020);
* second-order electric-dipole absorption and stimulated emission in a
  configurable unpolarized radiation field (EQ-013/EQ-015), including the
  lower/upper population loss terms required by trace conservation;
* spontaneous emission recycling and upper-state damping (EQ-014) in either
  - default ``flat_multiplet`` multi-term coupling: one common radiation
    tensor at an explicit reference frequency drives all three fine-structure
    components coherently, retaining radiative J-J' coherences; or
  - ``per_transition`` frequency-resolved coupling: each J transition uses the
    radiation tensor at its own frequency; cross-J radiative coherence source
    and cross-J spontaneous recycling are absent by construction (explicit
    secular/frequency-resolved approximation);
* collision model ``none`` (missing rates are recorded, never set to invented
  values);
* no photoionization/recombination or external population source (closed
  two-term system, fractional trace normalized to 1; absolute metastable
  abundance is outside the atomic engine).

The baseline radiation is unpolarized; K=1 radiation moments vanish, but the
density matrix retains orientation (K=1) and all other ranks so that future
circularly polarized pumping or other symmetry breaking can populate them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .atomic_system import BasisState, HeIAtomicSystem, TransitionData
from .constants import (
    BOHR_MAGNETON,
    PLANCK_CONSTANT,
    REDUCED_PLANCK_CONSTANT,
    SPEED_OF_LIGHT,
)
from .collisions import CollisionModel
from .coordinates import Frame
from .density_matrix import (
    block_to_tensors,
    density_tensors_same_level,
    hermitian_basis_matrices,
    hermiticity_error,
    min_eigenvalue_hermitian,
    pack_hermitian_block,
    tensor_coefficient,
    trace_of_hermitian_vector,
    unpack_hermitian_block,
)
from .errors import (
    IllConditionedSystemError,
    MissingCollisionDataError,
    SingularSteadyStateError,
    StatisticalEquilibriumError,
    UnphysicalSolutionError,
    ValidationError,
)
from .radiation_field import RadiationField, RadiationTensors
from .units import tesla_to_gauss


SEE_SCHEMA_VERSION = "1.0"
DEFAULT_CALCULATION_DATE = "2026-12-24"


@dataclass(frozen=True)
class SEESolverSettings:
    """Explicit tolerances and model choices for the SEE solve."""

    radiation_coupling_mode: str = "flat_multiplet"
    reference_frequency_hz: float | None = None
    include_stimulated_emission: bool = True
    collision_model: str = "none"
    method: str = "lu"
    condition_number_limit: float = 1e12
    residual_tolerance: float = 1e-8
    trace_tolerance: float = 1e-9
    positivity_tolerance: float = 1e-10
    raise_on_unphysical: bool = True

    def __post_init__(self) -> None:
        if self.radiation_coupling_mode not in {"flat_multiplet", "per_transition"}:
            raise ValidationError(
                "radiation_coupling_mode must be 'flat_multiplet' or 'per_transition'"
            )
        if self.collision_model not in {"none", "explicit_rates"}:
            raise ValidationError(
                "collision_model must be 'none' or 'explicit_rates'; collisions "
                "require an explicit CollisionModel with supplied rates, and "
                "missing rates are never invented"
            )
        if self.method != "lu":
            raise ValidationError(
                "density-matrix SEE solver currently supports method='lu' only"
            )
        if self.reference_frequency_hz is not None:
            f = float(self.reference_frequency_hz)
            if not math.isfinite(f) or f <= 0.0:
                raise ValidationError("reference_frequency_hz must be finite and > 0")
            object.__setattr__(self, "reference_frequency_hz", f)
        for name in (
            "condition_number_limit",
            "residual_tolerance",
            "trace_tolerance",
            "positivity_tolerance",
        ):
            v = float(getattr(self, name))
            if not math.isfinite(v) or v <= 0.0:
                raise ValidationError(f"{name} must be finite and > 0")
        if not isinstance(self.include_stimulated_emission, bool):
            raise ValidationError("include_stimulated_emission must be bool")
        if not isinstance(self.raise_on_unphysical, bool):
            raise ValidationError("raise_on_unphysical must be bool")


def weighted_transition_frequency(system: HeIAtomicSystem) -> float:
    """Strength-weighted mean 10830 frequency (weights g_u), used as flat reference."""
    num = 0.0
    den = 0.0
    for J in sorted(system.transitions):
        tr = system.transitions[J]
        w = float(tr.g_upper)
        num += w * tr.frequency_Hz
        den += w
    if den <= 0.0:
        raise ValidationError("no transitions available for reference frequency")
    return float(num / den)


def _embed_upper_block(
    block: np.ndarray, system: HeIAtomicSystem, upper_J: float
) -> np.ndarray:
    rows = system.indices_for_level("upper", upper_J)
    out = np.zeros((system.n_upper, system.n_lower), dtype=complex)
    out[rows, :] = block
    return out


def _kappa_from_einstein_A(A_ul: float, frequency_hz: float) -> float:
    """Coupling coefficient κ such that isotropic κ C = A_ul * nbar (EQ-011)."""
    if A_ul <= 0.0 or frequency_hz <= 0.0:
        raise ValidationError("A_ul and transition frequency must be positive")
    c = SPEED_OF_LIGHT.value
    h = PLANCK_CONSTANT.value
    return float(3.0 * A_ul * c * c / (16.0 * math.pi * h * frequency_hz**3))


@dataclass
class _RadiativeChannel:
    label: str
    frequency_hz: float
    kappa_s_inv: float
    C: np.ndarray  # 3x3 complex Hermitian
    D: list[np.ndarray]  # three upper x lower matrices
    A_lower_loss: np.ndarray
    B_upper_stim_loss: np.ndarray

    def apply_gains_and_losses(
        self,
        rho_l: np.ndarray,
        rho_u: np.ndarray,
        *,
        include_stimulated: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        dl = -0.5 * (self.A_lower_loss @ rho_l + rho_l @ self.A_lower_loss)
        du = np.zeros_like(rho_u)
        # Absorption gain in upper block.
        gain_u = np.zeros_like(rho_u)
        for i in range(3):
            Di = self.D[i]
            for j in range(3):
                cij = self.C[i, j]
                if cij == 0.0:
                    continue
                gain_u += cij * (Di @ rho_l @ self.D[j].conj().T)
        du += self.kappa_s_inv * gain_u
        if include_stimulated:
            # Stimulated lower gain and upper loss (same κ, C by detailed balance).
            gain_l = np.zeros_like(rho_l)
            for i in range(3):
                Di_dag = self.D[i].conj().T
                for j in range(3):
                    cij = self.C[i, j]
                    if cij == 0.0:
                        continue
                    gain_l += cij * (Di_dag @ rho_u @ self.D[j])
            dl += self.kappa_s_inv * gain_l
            du += -0.5 * (
                self.B_upper_stim_loss @ rho_u + rho_u @ self.B_upper_stim_loss
            )
        return dl, du


@dataclass
class _SpontaneousChannel:
    label: str
    L_ops: list[np.ndarray]  # lower x upper jump operators
    S_upper_loss: np.ndarray

    def apply(self, rho_u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gain_l = np.zeros(
            (self.L_ops[0].shape[0], self.L_ops[0].shape[0]), dtype=complex
        )
        for L in self.L_ops:
            gain_l += L @ rho_u @ L.conj().T
        loss_u = -0.5 * (self.S_upper_loss @ rho_u + rho_u @ self.S_upper_loss)
        return gain_l, loss_u


def _make_radiative_channels(
    system: HeIAtomicSystem,
    radiation_in_quantization_frame: RadiationField,
    settings: SEESolverSettings,
    reference_frequency_hz: float,
) -> tuple[list[_RadiativeChannel], list[_SpontaneousChannel], dict[str, Any]]:
    """Build absorption/stimulated/spontaneous channels for the selected mode."""
    channels: list[_RadiativeChannel] = []
    spont: list[_SpontaneousChannel] = []
    A_values = [system.transitions[J].A_ul_s for J in sorted(system.transitions)]
    if settings.radiation_coupling_mode == "flat_multiplet":
        A_common = float(np.mean(A_values))
        spread = (max(A_values) - min(A_values)) / max(A_common, 1e-300)
        if spread > 1e-8:
            raise StatisticalEquilibriumError(
                "flat_multiplet coherent coupling requires a common Einstein A "
                f"across the multiplet (relative spread {spread:.3e}); "
                "use per_transition mode or supply a model with consistent A"
            )
        rt = radiation_in_quantization_frame.tensors_at(reference_frequency_hz)
        D_all = system.dipole_cartesian_all()
        kappa = _kappa_from_einstein_A(A_common, reference_frequency_hz)
        A_l = np.zeros((system.n_lower, system.n_lower), dtype=complex)
        B_u = np.zeros((system.n_upper, system.n_upper), dtype=complex)
        for i in range(3):
            for j in range(3):
                cij = rt.C_cartesian[i, j]
                if cij == 0.0:
                    continue
                A_l += cij * (D_all[j].conj().T @ D_all[i])
                B_u += cij * (D_all[j] @ D_all[i].conj().T)
        A_l *= kappa
        B_u *= kappa
        channels.append(
            _RadiativeChannel(
                label="flat_multiplet_10830",
                frequency_hz=reference_frequency_hz,
                kappa_s_inv=kappa,
                C=rt.C_cartesian.copy(),
                D=D_all,
                A_lower_loss=A_l,
                B_upper_stim_loss=B_u,
            )
        )
        # Coherent spontaneous jump operators L_i = sum_J sqrt(A_J) D_i^{J†}
        # embedded in the full upper space (term-level dipole operator).
        L_ops = [
            np.zeros((system.n_lower, system.n_upper), dtype=complex) for _ in range(3)
        ]
        for J in (0.0, 1.0, 2.0):
            tr = system.transitions[J]
            D_J = system.dipole_cartesian_block(J)
            for i in range(3):
                D_emb = _embed_upper_block(D_J[i], system, J)
                L_ops[i] += math.sqrt(tr.A_ul_s) * D_emb.conj().T
        S_u = np.zeros((system.n_upper, system.n_upper), dtype=complex)
        for L in L_ops:
            S_u += L.conj().T @ L
        spont.append(
            _SpontaneousChannel(
                label="spontaneous_flat_multiplet_coherent",
                L_ops=L_ops,
                S_upper_loss=S_u,
            )
        )
        mode_info = {
            "mode": "flat_multiplet",
            "A_common_s-1": A_common,
            "kappa_s_inv_per_intensity_tensor": kappa,
            "flat_reference_frequency_hz": reference_frequency_hz,
            "flat_reference_frequency_is_weighted_mean": settings.reference_frequency_hz
            is None,
            "radiation_tensor_evaluation_frequency_hz": reference_frequency_hz,
            "radiative_J_Jp_coherences_retained": True,
            "spontaneous_cross_J_recycling": True,
            "approximation": (
                "Flat-spectrum multi-term radiation interaction: one unpolarized "
                "radiation tensor at the reference frequency couples all three "
                "10830 fine-structure components coherently (standard flat-spectrum "
                "multi-term approximation; fine-structure frequency differences "
                "remain in the Hamiltonian)."
            ),
        }
        return channels, spont, mode_info

    # per_transition frequency-resolved secular mode
    for J in (0.0, 1.0, 2.0):
        tr = system.transitions[J]
        rt = radiation_in_quantization_frame.tensors_at(tr.frequency_Hz)
        D_J_full = [
            _embed_upper_block(D_J_block, system, J)
            for D_J_block in system.dipole_cartesian_block(J)
        ]
        kappa = _kappa_from_einstein_A(tr.A_ul_s, tr.frequency_Hz)
        A_l = np.zeros((system.n_lower, system.n_lower), dtype=complex)
        B_u = np.zeros((system.n_upper, system.n_upper), dtype=complex)
        for i in range(3):
            for j in range(3):
                cij = rt.C_cartesian[i, j]
                if cij == 0.0:
                    continue
                A_l += cij * (D_J_full[j].conj().T @ D_J_full[i])
                B_u += cij * (D_J_full[j] @ D_J_full[i].conj().T)
        A_l *= kappa
        B_u *= kappa
        channels.append(
            _RadiativeChannel(
                label=f"transition_J{int(J)}",
                frequency_hz=tr.frequency_Hz,
                kappa_s_inv=kappa,
                C=rt.C_cartesian.copy(),
                D=D_J_full,
                A_lower_loss=A_l,
                B_upper_stim_loss=B_u,
            )
        )
        L_ops = []
        for i in range(3):
            L = math.sqrt(tr.A_ul_s) * D_J_full[i].conj().T
            L_ops.append(L)
        S_u = np.zeros((system.n_upper, system.n_upper), dtype=complex)
        for L in L_ops:
            S_u += L.conj().T @ L
        spont.append(
            _SpontaneousChannel(
                label=f"spontaneous_J{int(J)}",
                L_ops=L_ops,
                S_upper_loss=S_u,
            )
        )
    mode_info = {
        "mode": "per_transition",
        "radiation_tensor_evaluation_frequencies_hz": {
            f"J{int(J)}": system.transitions[J].frequency_Hz
            for J in sorted(system.transitions)
        },
        "radiative_J_Jp_coherences_retained": False,
        "spontaneous_cross_J_recycling": False,
        "approximation": (
            "Frequency-resolved secular coupling: each fine-structure transition uses "
            "the radiation tensor at its own frequency; cross-J radiative coherence "
            "sources and cross-J spontaneous recycling are omitted. The density "
            "matrix still retains all J-J' components and magnetic coupling."
        ),
    }
    return channels, spont, mode_info


class _SEEOperator:
    def __init__(
        self,
        system: HeIAtomicSystem,
        H_lower: np.ndarray,
        H_upper: np.ndarray,
        channels: list[_RadiativeChannel],
        spontaneous: list[_SpontaneousChannel],
        settings: SEESolverSettings,
        collision_model: CollisionModel | None = None,
    ) -> None:
        self.system = system
        self.H_lower = H_lower
        self.H_upper = H_upper
        self.channels = channels
        self.spontaneous = spontaneous
        self.collision_model = collision_model
        self.include_stimulated = settings.include_stimulated_emission

    def apply(
        self, rho_lower: np.ndarray, rho_upper: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        hbar = REDUCED_PLANCK_CONSTANT.value
        dl = -1j / hbar * (self.H_lower @ rho_lower - rho_lower @ self.H_lower)
        du = -1j / hbar * (self.H_upper @ rho_upper - rho_upper @ self.H_upper)
        for ch in self.channels:
            cl, cu = ch.apply_gains_and_losses(
                rho_lower, rho_upper, include_stimulated=self.include_stimulated
            )
            dl += cl
            du += cu
        for sp in self.spontaneous:
            sl, su = sp.apply(rho_upper)
            dl += sl
            du += su
        if self.collision_model is not None:
            cl, cu = self.collision_model.apply(rho_lower, rho_upper, self.system)
            dl += cl
            du += cu
        return dl, du


def solve_statistical_equilibrium(
    radiation: RadiationField,
    *,
    atomic_system: HeIAtomicSystem | None = None,
    magnetic_field_T: Iterable[float] = (0.0, 0.0, 0.0),
    magnetic_field_frame: Frame | None = None,
    quantization_frame: Frame | None = None,
    settings: SEESolverSettings | None = None,
    collision_model: CollisionModel | None = None,
) -> "StatisticalEquilibriumResult":
    """Solve the radiative-statistical-equilibrium density matrix.

    Parameters
    ----------
    radiation:
        Configurable RadiationField.  Its frame is the default frame for the
        magnetic-field vector and is rotated into the quantization frame.
    magnetic_field_T:
        Uniform magnetic field vector in tesla, expressed in
        ``magnetic_field_frame`` (default: ``radiation.frame``).  The
        quantization axis is chosen along B when |B|>0.
    quantization_frame:
        Explicit quantization frame used only when B=0 (default:
        ``radiation.frame``).  When B != 0 the magnetic frame constructed with
        z along B is the quantization frame.
    collision_model:
        Optional explicit ``CollisionModel``.  It is accepted only when
        ``settings.collision_model='explicit_rates'``; otherwise the collision
        baseline is 'none' and no collision term acts.
    """
    system = atomic_system or HeIAtomicSystem.load_default()
    settings = settings or SEESolverSettings()
    if not isinstance(radiation, RadiationField):
        raise ValidationError("radiation must be a RadiationField")
    if collision_model is not None:
        if not isinstance(collision_model, CollisionModel):
            raise ValidationError("collision_model must be a CollisionModel or None")
        if settings.collision_model != "explicit_rates":
            raise ValidationError(
                "a CollisionModel was supplied but settings.collision_model is "
                f"{settings.collision_model!r}; set collision_model='explicit_rates' "
                "explicitly"
            )
        collision_model.validate_for_solver(system)
    elif settings.collision_model == "explicit_rates":
        raise MissingCollisionDataError(
            "settings.collision_model='explicit_rates' requires an explicit "
            "CollisionModel; missing collision rates are never silently zeroed"
        )
    B_src = np.asarray(list(magnetic_field_T), dtype=float).reshape(-1)
    if B_src.shape != (3,) or not np.all(np.isfinite(B_src)):
        raise ValidationError("magnetic_field_T must be a finite 3-vector")
    src_frame = magnetic_field_frame or radiation.frame
    if not isinstance(src_frame, Frame):
        raise ValidationError("magnetic_field_frame must be a Frame")
    B_magnitude = float(np.linalg.norm(B_src))
    if B_magnitude > 0.0:
        B_world = src_frame.axes @ B_src
        x_hint_world = src_frame.axes @ np.array([1.0, 0.0, 0.0])
        quantization = Frame.from_z_axis(
            "magnetic", z_axis=B_world, x_hint=x_hint_world
        )
        # Vector in magnetic frame should be (0,0,B_magnitude) by construction.
        B_in_quant = quantization.world_to_local(B_world)
        if np.max(np.abs(B_in_quant - np.array([0.0, 0.0, B_magnitude]))) > 1e-9 * max(
            1.0, B_magnitude
        ):
            raise StatisticalEquilibriumError(
                "internal magnetic-frame construction failed"
            )
        magnetic_frame_name = quantization.name
        magnetic_frame_dict = {
            "name": quantization.name,
            "axes_columns_world": quantization.axes.tolist(),
        }
    else:
        if B_src.any():
            raise ValidationError("magnetic field norm vanished inconsistently")
        quantization = quantization_frame or radiation.frame
        if not isinstance(quantization, Frame):
            raise ValidationError("quantization_frame must be a Frame")
        magnetic_frame_name = None
        magnetic_frame_dict = None
    radiation_q = radiation.in_frame(quantization)
    reference_frequency = (
        settings.reference_frequency_hz
        if settings.reference_frequency_hz is not None
        else weighted_transition_frequency(system)
    )
    channels, spont, coupling_info = _make_radiative_channels(
        system, radiation_q, settings, reference_frequency
    )
    H_l, H_u = system.hamiltonian_blocks(field_tesla=B_magnitude)
    op = _SEEOperator(
        system, H_l, H_u, channels, spont, settings, collision_model=collision_model
    )

    d_l = system.n_lower
    d_u = system.n_upper
    N_l = d_l * d_l
    N_u = d_u * d_u
    N = N_l + N_u
    basis_l = hermitian_basis_matrices(d_l)
    basis_u = hermitian_basis_matrices(d_u)
    L_real = np.zeros((N, N), dtype=float)
    max_op_output = 0.0
    for k, Bmat in enumerate(basis_l):
        dl_m, du_m = op.apply(Bmat, np.zeros((d_u, d_u), dtype=complex))
        max_op_output = max(
            max_op_output,
            float(np.max(np.abs(dl_m))) if dl_m.size else 0.0,
            float(np.max(np.abs(du_m))) if du_m.size else 0.0,
        )
        dl_m = 0.5 * (dl_m + dl_m.conj().T)
        du_m = 0.5 * (du_m + du_m.conj().T)
        col = np.concatenate([pack_hermitian_block(dl_m), pack_hermitian_block(du_m)])
        L_real[:, k] = col
    for k, Bmat in enumerate(basis_u):
        dl_m, du_m = op.apply(np.zeros((d_l, d_l), dtype=complex), Bmat)
        max_op_output = max(
            max_op_output,
            float(np.max(np.abs(dl_m))) if dl_m.size else 0.0,
            float(np.max(np.abs(du_m))) if du_m.size else 0.0,
        )
        dl_m = 0.5 * (dl_m + dl_m.conj().T)
        du_m = 0.5 * (du_m + du_m.conj().T)
        col = np.concatenate([pack_hermitian_block(dl_m), pack_hermitian_block(du_m)])
        L_real[:, N_l + k] = col

    max_L = float(np.max(np.abs(L_real))) if L_real.size else 0.0
    rate_scale = max_L if max_L > 0.0 else 1.0
    A_scaled = L_real / rate_scale
    trace_row = np.zeros(N, dtype=float)
    trace_row[:N_l] = trace_of_hermitian_vector(d_l)
    # Careful: trace_of_hermitian_vector(d) returns length d^2 with first d ones,
    # which matches each block's packed coordinates; concatenate the two blocks.
    trace_row = np.concatenate(
        [trace_of_hermitian_vector(d_l), trace_of_hermitian_vector(d_u)]
    )
    trace_row_replaced = 0
    A_scaled[trace_row_replaced, :] = trace_row
    b = np.zeros(N, dtype=float)
    b[trace_row_replaced] = 1.0

    # SVD diagnostics for rank/conditioning (also gives a clear failure payload).
    sv = np.linalg.svd(A_scaled, compute_uv=False)
    s_max = float(sv[0]) if sv.size else 0.0
    s_min = float(sv[-1]) if sv.size else 0.0
    rank_tol = max(N, 1) * np.finfo(float).eps * max(s_max, 1.0)
    rank_est = int(np.sum(sv > rank_tol))
    nullity_est = int(N - rank_est)
    cond = (
        float(s_max / s_min) if s_min > 0.0 and math.isfinite(s_min) else float("inf")
    )
    diagnostics: dict[str, Any] = {
        "schema_version": SEE_SCHEMA_VERSION,
        "method": "direct dense LU (numpy.linalg.solve) on real Hermitian coordinates",
        "linear_system_dimension": int(N),
        "lower_block_dimension": int(d_l),
        "upper_block_dimension": int(d_u),
        "operator_max_abs_s_inv": float(max_L),
        "rate_scale_s_inv": float(rate_scale),
        "trace_row_replaced": int(trace_row_replaced),
        "condition_number": rep_float(cond),
        "singular_value_max": rep_float(s_max),
        "singular_value_min": rep_float(s_min),
        "rank_estimate": rank_est,
        "nullity_estimate": nullity_est,
        "rank_tolerance": rep_float(rank_tol),
        "matrix_scaling": "L / max_abs(L) with trace row set to unit trace coefficients",
        "settings": {
            "radiation_coupling_mode": settings.radiation_coupling_mode,
            "reference_frequency_hz": None
            if settings.reference_frequency_hz is None
            else float(settings.reference_frequency_hz),
            "include_stimulated_emission": bool(settings.include_stimulated_emission),
            "collision_model": settings.collision_model,
            "condition_number_limit": float(settings.condition_number_limit),
            "residual_tolerance": float(settings.residual_tolerance),
            "trace_tolerance": float(settings.trace_tolerance),
            "positivity_tolerance": float(settings.positivity_tolerance),
        },
        "convergence": {
            "iterative": False,
            "linear_solve": True,
            "tolerance_basis": "direct solve; residual/condition/trace/positivity checks",
        },
    }
    singular_values_summary = {
        "count": int(sv.size),
        "first_10": [rep_float(float(v)) for v in sv[:10]],
        "last_10": [rep_float(float(v)) for v in sv[-10:]],
    }
    diagnostics["singular_values_summary"] = singular_values_summary

    if not math.isfinite(cond) or s_min <= 0.0 or rank_est < N:
        msg = (
            "statistical-equilibrium linear system is singular/non-unique "
            f"(estimated rank {rank_est}/{N}, nullity {nullity_est}, "
            f"condition number {diagnostics['condition_number']}). "
            "This is physically expected for zero radiation input in the "
            "collision-free metastable lower level, where lower M populations "
            "are unconstrained; no unique steady state exists."
        )
        diagnostics["failure_reason"] = "singular_or_non_unique"
        raise SingularSteadyStateError(msg, details={"diagnostics": diagnostics})
    if cond > settings.condition_number_limit:
        diagnostics["failure_reason"] = "ill_conditioned"
        raise IllConditionedSystemError(
            "statistical-equilibrium linear system is ill-conditioned: "
            f"condition number {cond:.3e} exceeds limit {settings.condition_number_limit:.3e}",
            details={"diagnostics": diagnostics},
        )
    try:
        x = np.linalg.solve(A_scaled, b)
    except np.linalg.LinAlgError as exc:
        diagnostics["failure_reason"] = "linear_solver_exception"
        raise SingularSteadyStateError(
            f"linear solver failed: {exc}", details={"diagnostics": diagnostics}
        ) from exc
    if not np.all(np.isfinite(x)):
        diagnostics["failure_reason"] = "nonfinite_solution"
        raise StatisticalEquilibriumError(
            "linear solver returned non-finite values",
            details={"diagnostics": diagnostics},
        )
    residual_scaled = float(np.max(np.abs(A_scaled @ x - b)))
    linear_residual = float(np.max(np.abs(L_real @ x)))
    relative_residual = linear_residual / max(rate_scale, 1e-300)
    diagnostics["residual_scaled_inf"] = rep_float(residual_scaled)
    diagnostics["linear_residual_inf_s_inv"] = rep_float(linear_residual)
    diagnostics["relative_linear_residual"] = rep_float(relative_residual)

    rho_l = unpack_hermitian_block(x[:N_l], d_l)
    rho_u = unpack_hermitian_block(x[N_l:], d_u)
    trace_total = float(np.trace(rho_l).real + np.trace(rho_u).real)
    trace_error = abs(trace_total - 1.0)
    herm_l = hermiticity_error(rho_l)
    herm_u = hermiticity_error(rho_u)
    eig_l = np.linalg.eigvalsh(0.5 * (rho_l + rho_l.conj().T))
    eig_u = np.linalg.eigvalsh(0.5 * (rho_u + rho_u.conj().T))
    min_eig = float(min(eig_l.min(), eig_u.min()))
    diagnostics.update(
        {
            "trace_lower": float(np.trace(rho_l).real),
            "trace_upper": float(np.trace(rho_u).real),
            "trace_total": trace_total,
            "trace_error": rep_float(trace_error),
            "hermiticity_error_lower": rep_float(herm_l),
            "hermiticity_error_upper": rep_float(herm_u),
            "min_eigenvalue_lower": rep_float(float(eig_l.min())),
            "min_eigenvalue_upper": rep_float(float(eig_u.min())),
            "min_eigenvalue_global": rep_float(min_eig),
            "max_eigenvalue_lower": rep_float(float(eig_l.max())),
            "max_eigenvalue_upper": rep_float(float(eig_u.max())),
            "positivity_ok": bool(min_eig >= -settings.positivity_tolerance),
        }
    )
    failures: list[str] = []
    if residual_scaled > settings.residual_tolerance:
        failures.append(
            f"scaled residual {residual_scaled:.3e} > tolerance {settings.residual_tolerance:.3e}"
        )
    if trace_error > settings.trace_tolerance:
        failures.append(
            f"trace error {trace_error:.3e} > tolerance {settings.trace_tolerance:.3e}"
        )
    if min_eig < -settings.positivity_tolerance:
        failures.append(
            f"minimum eigenvalue {min_eig:.3e} < -positivity tolerance "
            f"{settings.positivity_tolerance:.3e}"
        )
    if max(herm_l, herm_u) > 1e-10:
        failures.append(f"Hermiticity error {max(herm_l, herm_u):.3e} too large")
    diagnostics["physical_checks_ok"] = len(failures) == 0
    diagnostics["physical_check_failures"] = failures
    if failures and settings.raise_on_unphysical:
        diagnostics["failure_reason"] = "; ".join(failures)
        raise UnphysicalSolutionError(
            "statistical-equilibrium solution failed physical checks: "
            + "; ".join(failures),
            details={"diagnostics": diagnostics},
        )

    # ------------------------------------------------------------- diagnostics
    tensors, tensor_herm_err = _extract_tensors(system, rho_l, rho_u)
    diagnostics["tensor_hermiticity_error"] = rep_float(tensor_herm_err)
    populations = _population_diagnostics(system, rho_l, rho_u)
    alignment = _alignment_diagnostics(system, tensors, populations)
    radiation_summary = _radiation_summary(
        radiation,
        radiation_q,
        quantization,
        B_src,
        src_frame,
        B_magnitude,
        reference_frequency,
        coupling_info,
        channels,
        settings,
    )
    collision_summary = _collision_summary(collision_model)
    assumptions = _assumptions(
        coupling_info,
        settings,
        B_magnitude,
        reference_frequency,
        collision_summary=collision_summary,
    )
    missing = _missing_parameter_dependencies(
        system, collision_summary=collision_summary
    )
    collision_label = (
        "none; missing rates documented"
        if collision_model is None
        else "explicit_rates; supplied rates only (see collision_summary)"
    )
    uncertainty = {
        "quantitative_propagation_available": False,
        "reason": (
            "Measured He I Lande g-factors and quantitative NIST A/f uncertainties "
            "are MISSING in the packaged atomic model; collision, photoionization "
            "and recombination rates are MISSING. Nominal values are used only "
            "as recorded in the atomic model; no uncertainty interval is fabricated."
        ),
        "lande_g_origin": (
            "DERIVED LS-coupling estimates (g_L=1, g_S=2); not measured"
            if system.g_L == 1.0 and system.g_S == 2.0
            else f"custom LS Hamiltonian g_L={system.g_L:g}, g_S={system.g_S:g}; sensitivity configuration, not measured"
        ),
        "a_ul_uncertainty_status": "MISSING (NIST accuracy code AAA only)",
        "f_lu_uncertainty_status": "MISSING (NIST accuracy code AAA only)",
        "collision_model": collision_label,
        "collision_uncertainty_note": (
            "No collision rates active."
            if collision_model is None
            else collision_summary.get("scientific_limitation", "")
        ),
        "numerical_tolerances": {
            "condition_number_limit": float(settings.condition_number_limit),
            "residual_tolerance": float(settings.residual_tolerance),
            "trace_tolerance": float(settings.trace_tolerance),
            "positivity_tolerance": float(settings.positivity_tolerance),
        },
    }
    warnings = list(failures) if failures else []
    if collision_model is not None:
        warnings.extend(collision_summary.get("result_warnings", []))
    result = StatisticalEquilibriumResult(
        schema_version=SEE_SCHEMA_VERSION,
        calculation_date=DEFAULT_CALCULATION_DATE,
        system_id=system.system_id,
        atomic_model_id=system.model_id,
        atomic_model_mode=system.mode,
        rho_lower=rho_l,
        rho_upper=rho_u,
        lower_basis=tuple(system.lower_states),
        upper_basis=tuple(system.upper_states),
        tensors=tensors,
        populations=populations,
        alignment=alignment,
        solver_diagnostics=diagnostics,
        radiation_summary=radiation_summary,
        atomic_system_summary=system.summary(),
        assumptions=assumptions,
        missing_parameters=missing,
        uncertainty=uncertainty,
        warnings=warnings,
        physical_checks_ok=len(failures) == 0,
        collision_summary=collision_summary,
    )
    return result


def rep_float(value: float) -> float | None:
    """JSON-safe float helper preserving non-finite sentinels as None/strings."""
    v = float(value)
    if math.isnan(v):
        return None
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    return v


def _extract_tensors(
    system: HeIAtomicSystem,
    rho_l: np.ndarray,
    rho_u: np.ndarray,
) -> tuple[dict[tuple[str, float, float, int, int], complex], float]:
    tensors: dict[tuple[str, float, float, int, int], complex] = {}
    lower_t = density_tensors_same_level(rho_l, 1.0)
    for (K, Q), val in lower_t.items():
        tensors[("lower", 1.0, 1.0, int(K), int(Q))] = complex(val)
    # Upper-term all ordered J,J' pairs.
    for J1 in (0.0, 1.0, 2.0):
        rows = system.indices_for_level("upper", J1)
        M1 = [st.M for st in system.states_for("upper", J1)]
        for J2 in (0.0, 1.0, 2.0):
            cols = system.indices_for_level("upper", J2)
            M2 = [st.M for st in system.states_for("upper", J2)]
            block = rho_u[np.ix_(rows, cols)]
            tblock = block_to_tensors(block, J1, J2, M1, M2)
            for (K, Q), val in tblock.items():
                tensors[("upper", float(J1), float(J2), int(K), int(Q))] = complex(val)
    # Verify EQ-005 relation across all stored ordered pairs.
    max_err = 0.0
    scale = max(1.0, float(np.max(np.abs(rho_l))) + float(np.max(np.abs(rho_u))))
    for J1 in (0.0, 1.0, 2.0):
        for J2 in (0.0, 1.0, 2.0):
            for K in range(int(abs(J1 - J2)), int(J1 + J2) + 1):
                for Q in range(-K, K + 1):
                    val12 = tensors[("upper", J1, J2, K, Q)]
                    if ("upper", J1, J2, K, -Q) not in tensors:
                        continue
                    # EQ-005 for rho^K_Q(J,J'): relate (J1,J2,Q) to (J2,J1,-Q)
                    if ("upper", J2, J1, K, -Q) in tensors:
                        rhs = (-1.0 if int(round(J1 - J2 - Q)) % 2 else 1.0) * np.conj(
                            tensors[("upper", J2, J1, K, -Q)]
                        )
                        err = abs(val12 - rhs)
                        max_err = max(max_err, err)
    # Lower EQ-005 same-J check.
    for K in range(0, 3):
        for Q in range(-K, K + 1):
            val = tensors[("lower", 1.0, 1.0, K, Q)]
            partner = tensors[("lower", 1.0, 1.0, K, -Q)]
            expected = (-1.0 if Q % 2 else 1.0) * np.conj(partner)
            max_err = max(max_err, abs(val - expected))
    return tensors, float(max_err / scale)


def _population_diagnostics(
    system: HeIAtomicSystem,
    rho_l: np.ndarray,
    rho_u: np.ndarray,
) -> dict[str, Any]:
    lower_M = {
        float(st.M): float(rho_l[st.block_index, st.block_index].real)
        for st in system.lower_states
    }
    lower_sum = float(sum(lower_M.values()))
    upper_level = {}
    upper_M: dict[str, float] = {}
    for J in (0.0, 1.0, 2.0):
        vals = {}
        for st in system.states_for("upper", J):
            p = float(rho_u[st.block_index, st.block_index].real)
            vals[st.M] = p
            upper_M[f"J={J:g},M={st.M:+g}"] = p
        upper_level[f"J={J:g}"] = float(sum(vals.values()))
    return {
        "lower_total_trace": lower_sum,
        "lower_level_population": lower_sum,
        "lower_sublevel_populations": {
            f"M={m:+g}": v for m, v in sorted(lower_M.items())
        },
        "lower_sublevel_populations_normalized_to_lower_trace": {
            f"M={m:+g}": (v / lower_sum if lower_sum != 0.0 else None)
            for m, v in sorted(lower_M.items())
        },
        "upper_total_trace": float(sum(upper_level.values())),
        "upper_level_populations": upper_level,
        "upper_sublevel_populations": upper_M,
        "total_population_sum": float(lower_sum + sum(upper_level.values())),
        "level_degeneracy_ratio_note": "populations are fractional trace-normalized, not number densities",
    }


def _alignment_diagnostics(
    system: HeIAtomicSystem,
    tensors: dict[tuple[str, float, float, int, int], complex],
    populations: dict[str, Any],
) -> dict[str, Any]:
    def norm_rank(term: str, K: int) -> float:
        vals = [
            abs(val)
            for (t, J1, J2, k, q), val in tensors.items()
            if t == term and k == K
        ]
        return float(math.sqrt(sum(v * v for v in vals)))

    def norm_diag_rank(term: str, K: int) -> float:
        vals = [
            abs(val)
            for (t, J1, J2, k, q), val in tensors.items()
            if t == term and J1 == J2 and k == K
        ]
        return float(math.sqrt(sum(v * v for v in vals)))

    lower_k_norms = {f"K={K}": norm_rank("lower", K) for K in range(0, 3)}
    upper_k_norms = {f"K={K}": norm_rank("upper", K) for K in range(0, 5)}
    lower_diag_k_norms = {f"K={K}": norm_diag_rank("lower", K) for K in range(0, 3)}
    upper_diag_k_norms = {f"K={K}": norm_diag_rank("upper", K) for K in range(0, 5)}
    lower_alignment_norm = float(
        math.sqrt(sum(norm_rank("lower", K) ** 2 for K in (2,)))
    )
    lower_orientation_norm = norm_rank("lower", 1)
    upper_alignment_norm = float(
        math.sqrt(sum(norm_rank("upper", K) ** 2 for K in (2, 3, 4)))
    )
    upper_orientation_norm = norm_rank("upper", 1)
    rho20 = tensors[("lower", 1.0, 1.0, 2, 0)]
    rho21 = tensors[("lower", 1.0, 1.0, 2, 1)]
    rho22 = tensors[("lower", 1.0, 1.0, 2, 2)]
    lower_trace = float(populations["lower_total_trace"])
    # Alignment fraction relative to lower population (if nonzero).
    alignment_fraction = (
        lower_alignment_norm / (lower_trace * math.sqrt(1.0 / 3.0))
        if lower_trace > 0.0
        else None
    )  # rough scale: rho00 = trace/sqrt3; documented as diagnostic only
    return {
        "lower_rank_norms": lower_k_norms,
        "lower_diagonal_rank_norms": lower_diag_k_norms,
        "lower_alignment_K2_norm": lower_alignment_norm,
        "lower_orientation_K1_norm": lower_orientation_norm,
        "lower_rho20": {"real": float(rho20.real), "imag": float(rho20.imag)},
        "lower_rho21": {"real": float(rho21.real), "imag": float(rho21.imag)},
        "lower_rho22": {"real": float(rho22.real), "imag": float(rho22.imag)},
        "lower_alignment_norm_over_lower_trace_scale": alignment_fraction,
        "upper_rank_norms": upper_k_norms,
        "upper_diagonal_rank_norms": upper_diag_k_norms,
        "upper_alignment_K2_K3_K4_norm": upper_alignment_norm,
        "upper_orientation_K1_norm": upper_orientation_norm,
        "note": (
            "Tensor norms are unweighted Frobenius norms over stored components; "
            "the alignment fraction diagnostic divides by lower trace times "
            "sqrt(1/3) (the rho^2 norm of a pure J=1 aligned unit-trace state "
            "scale) and is not an observable degree of polarization."
        ),
    }


def _radiation_summary(
    radiation: RadiationField,
    radiation_q: RadiationField,
    quantization: Frame,
    B_src: np.ndarray,
    src_frame: Frame,
    B_magnitude: float,
    reference_frequency: float,
    coupling_info: dict[str, Any],
    channels: list[_RadiativeChannel],
    settings: SEESolverSettings,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "radiation_label": radiation.label,
        "input_frame": radiation.frame.name,
        "quantization_frame": quantization.name,
        "magnetic_field_frame_used_for_input": src_frame.name,
        "rotation_radiation_to_quantization": radiation.frame.rotation_to(
            quantization
        ).tolist(),
        "magnetic_field_vector_input_frame_T": [float(v) for v in B_src],
        "magnetic_field_magnitude_T": float(B_magnitude),
        "magnetic_field_magnitude_G": float(tesla_to_gauss(B_magnitude)),
        "reference_frequency_hz": float(reference_frequency),
        "coupling": coupling_info,
        "include_stimulated_emission": bool(settings.include_stimulated_emission),
        "collision_model": settings.collision_model,
        "radiation_field_description": radiation.describe(),
        "radiation_field_description_quantization_frame": radiation_q.describe(),
    }
    if settings.radiation_coupling_mode == "flat_multiplet":
        rt = radiation_q.tensors_at(reference_frequency)
        summary["radiation_tensors_at_reference"] = rt.to_dict()
        summary["transition_frequencies_hz"] = {
            channel.label: float(channel.frequency_hz) for channel in channels
        }
    else:
        summary["radiation_tensors_at_transition_frequencies"] = {
            channel.label: radiation_q.tensors_at(channel.frequency_hz).to_dict()
            for channel in channels
        }
    summary["radiative_channel_coefficients"] = [
        {
            "label": ch.label,
            "frequency_hz": float(ch.frequency_hz),
            "kappa_s_inv_per_intensity_tensor": float(ch.kappa_s_inv),
        }
        for ch in channels
    ]
    return summary


def _collision_summary(collision_model: CollisionModel | None) -> dict[str, Any]:
    if collision_model is None:
        return {
            "collision_model": "none",
            "model_id": "none",
            "active_process_count": 0,
            "processes": [],
            "elastic_records": [],
            "missing_required_processes": [
                "rank_resolved_depolarization_lower_K1",
                "rank_resolved_depolarization_lower_K2",
                "rank_resolved_depolarization_upper_K1",
                "rank_resolved_depolarization_upper_K2",
                "inelastic_excitation_deexcitation_lower_upper",
                "collisional_alignment_transfer_matrix",
                "elastic_neutral_pressure_broadening",
                "He2S3_H_spin_exchange_rate",
                "photoionization_He2S3_2P3_table",
                "radiative_recombination_table",
            ],
            "policy": (
                "No collisional operator is active. Missing collision rates are "
                "explicitly recorded and are not replaced by invented zeros as a "
                "physical claim."
            ),
            "scientific_limitation": (
                "Collision-free two-term model; not validated for high-density "
                "atmospheres where depolarizing/inelastic collisions matter."
            ),
        }
    summary = collision_model.describe(system=None)
    warnings: list[str] = []
    missing = summary.get("missing_required_processes", [])
    if missing:
        warnings.append(
            "collision model is partial; missing processes: " + ", ".join(missing)
        )
    flags = summary.get("quality_flags", {})
    if flags.get("order_of_magnitude_processes"):
        warnings.append(
            "order-of-magnitude collision rates active (not exact/established): "
            + ", ".join(flags["order_of_magnitude_processes"])
        )
    if flags.get("sensitivity_assumed_processes"):
        warnings.append(
            "sensitivity-assumed collision rates active (controlled test inputs, "
            "not experimentally established): "
            + ", ".join(flags["sensitivity_assumed_processes"])
        )
    if flags.get("rank_independent_depolarization_processes"):
        warnings.append(
            "rank-independent depolarization approximation active: "
            + ", ".join(flags["rank_independent_depolarization_processes"])
        )
    if not summary.get("trace_conserving_internal_transfer", True):
        warnings.append(
            "external-loss collision channel active; collision operator is trace-changing "
            "and trace normalization fixes total fractional population only"
        )
    summary["result_warnings"] = warnings
    return summary


def _assumptions(
    coupling_info: dict[str, Any],
    settings: SEESolverSettings,
    B_magnitude: float,
    reference_frequency: float,
    *,
    collision_summary: dict[str, Any] | None = None,
) -> list[str]:
    cs = collision_summary or {"collision_model": "none"}
    if cs.get("collision_model") == "none":
        collision_text = (
            "Collision model is 'none': no collisional depolarization, population "
            "transfer, pressure broadening or alignment transfer is included. "
            "atomic-model collision parameters are MISSING and are not replaced by zeros "
            "as a physical claim."
        )
    else:
        missing = cs.get("missing_required_processes", [])
        collision_text = (
            "Collision model is 'explicit_rates': only the supplied collision "
            "processes act in the SEE; no omitted channel is assigned a hidden "
            "rate. Missing required processes: "
            + (", ".join(missing) if missing else "none")
            + ". Partial/order-of-magnitude/sensitivity flags are recorded in "
            "collision_summary."
        )
    return [
        coupling_info["approximation"],
        "Incident radiation is unpolarized (K=1 radiation tensors vanish); "
        "rank-1 atomic orientation is retained in the density matrix but is not "
        "radiatively pumped by circular polarization in this stage.",
        "Second-order electric-dipole radiation interaction in the Markovian "
        "flat-spectrum/multi-term formalism; optical coherences between 2^3S and "
        "2^3P are eliminated and the optical frequency is removed in the rotating frame.",
        "Full Hermitian density matrix blocks are retained: lower J=1 (K=0,1,2) "
        "and upper J=0,1,2 with all allowed J-J' coherences within 2^3P.",
        collision_text,
        "Closed two-term atom: no photoionization, recombination, cascade or "
        "external population source/sink; trace is normalized to 1 and absolute "
        "2^3S/2^3P abundance is not predicted. 2^3S is metastable.",
        "No 3^3 terms, 3888/7065/5876 A pumping, hyperfine structure or 3He are "
        "included; baseline is 4He I M2-A NIST two-term model.",
        "Landé g-factors are derived LS-coupling estimates with g_L=1, g_S=2, "
        "not measured values; magnetic Hamiltonian is exact within each LS term "
        "(no inter-term mixing).",
        "Stimulated emission is "
        + (
            "included"
            if settings.include_stimulated_emission
            else "disabled explicitly"
        )
        + ".",
        "Radiation field is an explicitly supplied input (not solar/Allen unless "
        "the user supplied such a field externally); no host-star SED is assumed.",
        "No planetary atmosphere, transit geometry, radiative transfer, line "
        "coefficient or magnetic inversion is implemented in this stage.",
    ]


def _missing_parameter_dependencies(
    system: HeIAtomicSystem,
    *,
    collision_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cs = collision_summary or {"collision_model": "none", "processes": []}
    names = set(system.missing_parameter_names)
    impacts = {}
    impact_map = {
        "AT_measured_lande_g_HeI_2S3_2P3": {
            "used_in_this_calculation": True,
            "substitution": "LS-coupling DERIVED g values (2.0; 0,1.5,1.5) from atomic model",
            "affected_quantities": [
                "H_B",
                "Zeeman coherences",
                "Hanle scales",
                "Larmor precession",
            ],
        },
        "AT_HeI_10830_A_uncertainty": {
            "used_in_this_calculation": True,
            "substitution": "nominal NIST A_ul=1.0216e7 s^-1; no uncertainty interval",
            "affected_quantities": [
                "spontaneous/absorption rates",
                "kappa coupling",
                "alignment amplitude",
            ],
        },
        "AT_HeI_10830_f_uncertainty": {
            "used_in_this_calculation": True,
            "substitution": "nominal NIST f_lu; used only for model cross-checks",
            "affected_quantities": ["radiative-rate normalization cross-check"],
        },
        "COL_He2S3_H_spin_exchange_rate": {
            "used_in_this_calculation": False,
            "substitution": "collision_model='none' (zero collisional operator, explicitly flagged)",
            "affected_quantities": [
                "lower-level coherence relaxation",
                "alignment amplitude",
            ],
        },
        "COL_photoionization_He2S3_2P3_cross_section_table": {
            "used_in_this_calculation": False,
            "substitution": "closed two-term atom; no photoionization sink",
            "affected_quantities": [
                "absolute metastable population",
                "external source/sink",
            ],
        },
        "COL_radiative_recombination_He_to_2S3_2P3_table": {
            "used_in_this_calculation": False,
            "substitution": "closed two-term atom; no recombination source",
            "affected_quantities": ["absolute metastable population", "level balance"],
        },
        "COL_electron_impact_state_to_state_M_rates": {
            "used_in_this_calculation": False,
            "substitution": "collision_model='none'",
            "affected_quantities": [
                "level/M-sublevel populations",
                "alignment transfer",
            ],
        },
        "COL_rank_dependent_depolarization_2S3_2P3": {
            "used_in_this_calculation": False,
            "substitution": "collision_model='none'",
            "affected_quantities": ["K=1,2 coherence decay", "Hanle/alignment"],
        },
        "COL_collisional_alignment_transfer_matrix": {
            "used_in_this_calculation": False,
            "substitution": "collision_model='none'",
            "affected_quantities": ["inter-level alignment transfer"],
        },
        "COL_neutral_pressure_broadening_damping": {
            "used_in_this_calculation": False,
            "substitution": "not needed for zero-width atomic SEE; RT not implemented here",
            "affected_quantities": ["line profiles (future RT)"],
        },
        "COL_other_ionization_excitation_cascade_rates": {
            "used_in_this_calculation": False,
            "substitution": "omitted; closed two-term atom",
            "affected_quantities": ["population balance beyond 2^3S/2^3P"],
        },
        "AT_HeI_extended_3S3_3P3_3D3_NIST_A_f": {
            "used_in_this_calculation": False,
            "substitution": "M2-B extended model not used; baseline M2-A only",
            "affected_quantities": [
                "extended five-term pumping (not part of baseline)"
            ],
        },
        "AT_HeI_10830_observed_wavelength": {
            "used_in_this_calculation": False,
            "substitution": "NIST Ritz vacuum wavelength; observed value not needed",
            "affected_quantities": ["wavelength provenance only"],
        },
    }
    for name in sorted(names):
        impacts[name] = impact_map.get(
            name,
            {
                "used_in_this_calculation": False,
                "substitution": "not used; documented MISSING in atomic model",
                "affected_quantities": [],
            },
        )
    is_explicit = cs.get("collision_model") != "none"
    if is_explicit:
        procs = list(cs.get("processes", []))
        elastic = list(cs.get("elastic_records", []))
        cats = {p.get("category") for p in procs}
        proc_ids = [str(p.get("process_id", "")) for p in procs]
        if "depolarizing" in cats:
            impacts["COL_rank_dependent_depolarization_2S3_2P3"] = {
                "used_in_this_calculation": True,
                "substitution": "explicitly supplied depolarization process(es): "
                + ", ".join(
                    pid
                    for p in procs
                    if p.get("category") == "depolarizing"
                    for pid in [str(p.get("process_id"))]
                ),
                "affected_quantities": ["K=1,2 coherence decay", "Hanle/alignment"],
                "caveat": "supplied rates may be partial/order-of-magnitude/rank-independent; see collision_summary",
            }
        if cats & {
            "level_transfer",
            "inelastic_excitation",
            "inelastic_deexcitation",
            "external_loss",
        }:
            impacts["COL_electron_impact_state_to_state_M_rates"] = {
                "used_in_this_calculation": True,
                "substitution": "explicitly supplied level-transfer process(es): "
                + ", ".join(
                    str(p.get("process_id"))
                    for p in procs
                    if p.get("category")
                    in {
                        "level_transfer",
                        "inelastic_excitation",
                        "inelastic_deexcitation",
                        "external_loss",
                    }
                ),
                "affected_quantities": [
                    "level/M-sublevel populations",
                    "alignment transfer",
                ],
                "caveat": "isotropic M-averaged transfer unless rates are further resolved; see collision_summary",
            }
        if "alignment_transfer" in cats:
            impacts["COL_collisional_alignment_transfer_matrix"] = {
                "used_in_this_calculation": True,
                "substitution": "explicitly supplied K/Q-conserving transfer process(es): "
                + ", ".join(
                    str(p.get("process_id"))
                    for p in procs
                    if p.get("category") == "alignment_transfer"
                ),
                "affected_quantities": ["inter-level alignment transfer"],
            }
        if elastic or "broadening" in cats or "elastic" in cats:
            impacts["COL_neutral_pressure_broadening_damping"] = {
                "used_in_this_calculation": False,
                "substitution": "elastic/broadening record(s) supplied and stored, but zero-width atomic SEE does not consume line-profile damping",
                "affected_quantities": ["line profiles (future RT)"],
                "supplied_process_ids": [
                    str(p.get("process_id"))
                    for p in elastic + procs
                    if p.get("category") in {"elastic", "broadening"}
                ],
            }
        if any("He2S3_H" in pid or "he2s3_h" in pid.lower() for pid in proc_ids):
            impacts["COL_He2S3_H_spin_exchange_rate"] = {
                "used_in_this_calculation": True,
                "substitution": "explicitly supplied He(2^3S)+H process(es): "
                + ", ".join(pid for pid in proc_ids if "he2s3_h" in pid.lower()),
                "affected_quantities": [
                    "lower-level coherence relaxation",
                    "alignment amplitude",
                ],
            }
        if any(p.get("category") == "external_loss" for p in procs):
            impacts["COL_other_ionization_excitation_cascade_rates"] = {
                "used_in_this_calculation": True,
                "substitution": "explicit external-loss channel(s); return sources remain omitted",
                "affected_quantities": ["relative lower/upper population balance"],
                "caveat": "trace-changing sink; absolute metastable population still not determined",
            }
    return {
        "collision_model": "explicit_rates" if is_explicit else "none",
        "missing_parameter_names": sorted(names),
        "dependencies": impacts,
        "policy": "No missing atomic parameter is replaced by an invented value; "
        "nominal atomic model inputs are used with explicit provenance; "
        "collision rates are used only when explicitly supplied and labelled.",
    }


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class StatisticalEquilibriumResult:
    schema_version: str
    calculation_date: str
    system_id: str
    atomic_model_id: str
    atomic_model_mode: str
    rho_lower: np.ndarray
    rho_upper: np.ndarray
    lower_basis: tuple[BasisState, ...]
    upper_basis: tuple[BasisState, ...]
    tensors: dict[tuple[str, float, float, int, int], complex]
    populations: dict[str, Any]
    alignment: dict[str, Any]
    solver_diagnostics: dict[str, Any]
    radiation_summary: dict[str, Any]
    atomic_system_summary: dict[str, Any]
    assumptions: list[str]
    missing_parameters: dict[str, Any]
    uncertainty: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    physical_checks_ok: bool = True
    collision_summary: dict[str, Any] = field(default_factory=dict)

    def tensor(
        self,
        term_key: str,
        J1: float,
        J2: float,
        K: int,
        Q: int,
    ) -> complex:
        key = (term_key, float(J1), float(J2), int(K), int(Q))
        if key not in self.tensors:
            raise KeyError(f"no density tensor component {key}")
        return complex(self.tensors[key])

    def tensor_dict_for(
        self, term_key: str, J1: float, J2: float | None = None
    ) -> dict[tuple[int, int], complex]:
        out = {}
        for (t, j1, j2, K, Q), val in self.tensors.items():
            if (
                t == term_key
                and abs(j1 - J1) < 1e-9
                and (J2 is None or abs(j2 - J2) < 1e-9)
            ):
                out[(K, Q)] = val
        return out

    @property
    def trace_lower(self) -> float:
        return float(np.trace(self.rho_lower).real)

    @property
    def trace_upper(self) -> float:
        return float(np.trace(self.rho_upper).real)

    @property
    def trace_total(self) -> float:
        return self.trace_lower + self.trace_upper

    def lower_normalized_populations(self) -> dict[str, float]:
        tr = self.trace_lower
        if tr == 0.0:
            raise StatisticalEquilibriumError("lower trace is zero; cannot normalize")
        out = {}
        for st in self.lower_basis:
            out[f"M={st.M:+g}"] = float(
                self.rho_lower[st.block_index, st.block_index].real / tr
            )
        return out

    def free_energy_like_lower(self) -> dict[str, Any]:
        """Simple population summary without inventing thermodynamic energy."""
        return {
            "trace_lower": self.trace_lower,
            "normalized_sublevel_populations": self.lower_normalized_populations(),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "calculation_date": self.calculation_date,
            "system_id": self.system_id,
            "atomic_model": {
                "identifier": self.atomic_model_id,
                "mode": self.atomic_model_mode,
                "summary": _json_safe(self.atomic_system_summary),
            },
            "density_matrix": {
                "rho_lower_real": self.rho_lower.real.tolist(),
                "rho_lower_imag": self.rho_lower.imag.tolist(),
                "rho_upper_real": self.rho_upper.real.tolist(),
                "rho_upper_imag": self.rho_upper.imag.tolist(),
                "lower_basis": [st.to_dict() for st in self.lower_basis],
                "upper_basis": [st.to_dict() for st in self.upper_basis],
            },
            "density_tensors": [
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
                for (term, J1, J2, K, Q), val in sorted(self.tensors.items())
            ],
            "populations": _json_safe(self.populations),
            "alignment": _json_safe(self.alignment),
            "solver_diagnostics": _json_safe(self.solver_diagnostics),
            "radiation": _json_safe(self.radiation_summary),
            "collision_summary": _json_safe(self.collision_summary),
            "assumptions": list(self.assumptions),
            "missing_parameters": _json_safe(self.missing_parameters),
            "uncertainty": _json_safe(self.uncertainty),
            "warnings": list(self.warnings),
            "physical_checks_ok": bool(self.physical_checks_ok),
        }

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
        return target


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return rep_float(float(value))
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, complex):
        return {"real": float(value.real), "imag": float(value.imag)}
    return value
