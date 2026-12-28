"""Zeeman-effect module for the He I 10830 M2-A model (magnetic/collision stage).

Implements:

* exact within-term field-dressed eigenstates of ``H_atom + H_B`` for the
  lower 2^3S (J=1) and upper 2^3P (J=0,1,2) terms at arbitrary field strength
  (EQ-017/EQ-020), including Paschen-Back J mixing;
* magnetic energy shifts, sublevel splittings, weak-field Lande reference
  shifts, allowed E1 transitions, pi/sigma(q) labels and transition strengths
  from the same LS/CG dipole blocks used by the density-matrix SEE;
* polarization-dependent dipole weights for an explicit line of sight and
  EQ-063a sky basis (a geometric transition diagnostic, not a transfer/RT
  emergent spectrum);
* explicit weak-field validity diagnostics and warnings; the weak-field
  formula is never silently used outside its justified regime.

The module does not implement radiative transfer, planetary geometry or
inversion.  All frequencies are vacuum frequencies in Hz; energies are also
reported in cm^-1 and MHz/GHz shifts for diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Iterable

import numpy as np

from .atomic_system import HeIAtomicSystem
from .constants import BOHR_MAGNETON, PLANCK_CONSTANT
from .coordinates import Frame, observer_frame
from .errors import ValidationError, WeakFieldApproximationError
from .units import cm_to_joule, tesla_to_gauss


ZEEMAN_SCHEMA_VERSION = "1.0"
ZEEMAN_CALCULATION_DATE = "2026-12-24"

_PI_SIGMA_LABEL = {-1: "sigma_minus", 0: "pi", 1: "sigma_plus"}


def _as_real_float(value: Any, name: str) -> float:
    v = float(value)
    if not math.isfinite(v):
        raise ValidationError(f"{name} must be finite")
    return v


def _zero_field_branch_js(
    system: HeIAtomicSystem, term_key: str, M: float
) -> list[float]:
    states = system.states_for(term_key)
    allowed = sorted({float(st.J) for st in states if abs(st.M - M) < 1e-9})
    energies = {st.J: st.energy_cm for st in states}
    return sorted(allowed, key=lambda J: (energies[J], J))


def _field_dressed_term(
    system: HeIAtomicSystem,
    term_key: str,
    field_tesla: float,
    *,
    energies_cm_override: dict[float, float] | None = None,
) -> dict[str, Any]:
    """Return field-dressed eigenstates per M for one term."""
    states = system.lower_states if term_key == "lower" else system.upper_states
    e_ref_J = cm_to_joule(
        system.term_reference_energy_cm(
            term_key, energies_cm_override=energies_cm_override
        )
    )
    H_B = system.magnetic_hamiltonian_term(
        term_key, field_tesla, energies_cm_override=energies_cm_override
    )
    H_0 = system.magnetic_hamiltonian_term(
        term_key, 0.0, energies_cm_override=energies_cm_override
    )
    energies0 = {st.J: st.energy_cm for st in states}
    out_by_M: dict[float, list[dict[str, Any]]] = {}
    for M in sorted({float(st.M) for st in states}):
        idx = [st.block_index for st in states if abs(st.M - M) < 1e-9]
        # sort by J ascending for deterministic branch continuation
        idx.sort(key=lambda i: (states[i].J, states[i].block_index))
        basis_J = [float(states[i].J) for i in idx]
        Hm = H_B[np.ix_(idx, idx)]
        Hm0 = H_0[np.ix_(idx, idx)]
        vals, vecs = np.linalg.eigh(Hm)
        vals0, _ = np.linalg.eigh(Hm0)
        # At B=0 eigenvalues are sorted in ascending order; branch i at finite
        # B is continued by sorted eigenvalue order, and zero-field J labels
        # are assigned from the B=0 sorted branch energies.
        zero_js_sorted = sorted(basis_J, key=lambda J: (energies0[J], J))
        states_M = []
        for i, val in enumerate(vals):
            vec = vecs[:, i]
            probs = np.abs(vec) ** 2
            zero_J = float(zero_js_sorted[i]) if i < len(zero_js_sorted) else None
            dom_idx = int(np.argmax(probs))
            e0_phys = float(vals0[i] + e_ref_J) if i < len(vals0) else float("nan")
            e_phys = float(val + e_ref_J)
            states_M.append(
                {
                    "term_key": term_key,
                    "M": float(M),
                    "branch_index": int(i),
                    "zero_field_J": zero_J,
                    "eigenvalue_J_relative_to_ref": float(val),
                    "physical_energy_J": e_phys,
                    "zero_field_physical_energy_J": e0_phys,
                    "magnetic_energy_shift_J": float(e_phys - e0_phys),
                    "magnetic_energy_shift_cm": float(
                        (e_phys - e0_phys) / cm_to_joule(1.0)
                    ),
                    "eigenvalue_cm": float(val / cm_to_joule(1.0)),
                    "basis_J": list(basis_J),
                    "eigenvector_real": vec.real.tolist(),
                    "eigenvector_imag": vec.imag.tolist(),
                    "basis_probabilities_by_J": {
                        f"J={J:g}": float(probs[j]) for j, J in enumerate(basis_J)
                    },
                    "dominant_basis_J_current": float(basis_J[dom_idx]),
                    "dominant_probability": float(probs[dom_idx]),
                    "mixing_fraction_non_dominant": float(1.0 - probs[dom_idx]),
                }
            )
        out_by_M[M] = states_M
    return {
        "term_key": term_key,
        "term_label": system.terms[term_key]["label"],
        "reference_energy_J": float(e_ref_J),
        "levels_by_M": out_by_M,
    }


def _full_vector_from_dressed(
    system: HeIAtomicSystem,
    term_key: str,
    state: dict[str, Any],
) -> np.ndarray:
    states = system.lower_states if term_key == "lower" else system.upper_states
    n = len(states)
    out = np.zeros(n, dtype=complex)
    M = float(state["M"])
    idx = [st.block_index for st in states if abs(st.M - M) < 1e-9]
    idx.sort(key=lambda i: (states[i].J, states[i].block_index))
    vec = np.asarray(state["eigenvector_real"]) + 1j * np.asarray(
        state["eigenvector_imag"]
    )
    for j, bi in enumerate(idx):
        out[bi] = vec[j]
    return out


def _full_dipole_matrices(
    system: HeIAtomicSystem,
) -> tuple[dict[int, np.ndarray], list[np.ndarray]]:
    """Spherical q and Cartesian x,y,z dipole blocks in full basis."""
    n_u = system.n_upper
    n_l = system.n_lower
    sph = {q: np.zeros((n_u, n_l), dtype=complex) for q in (-1, 0, 1)}
    cart = [np.zeros((n_u, n_l), dtype=complex) for _ in range(3)]
    for J in (0.0, 1.0, 2.0):
        rows = system.indices_for_level("upper", J)
        # system blocks use M-ascending rows and lower states in M order
        b_sph = system.dipole_spherical_block(J)
        b_cart = system.dipole_cartesian_block(J)
        for q in (-1, 0, 1):
            sph[q][rows, :] = b_sph[q]
        for i in range(3):
            cart[i][rows, :] = b_cart[i]
    return sph, cart


def _dipole_stokes_from_vector(
    d_vec_obs: np.ndarray,
) -> dict[str, float | None]:
    """EQ-063a polarization of one dipole transition for observer frame z=k.

    The complex transverse dipole components (E_x,E_y) are taken directly as
    the projections of the transition dipole vector onto the observer EQ-063a
    sky basis (x cross y = k).  This is a transition-geometry diagnostic; no
    absolute emissivity or HAZEL sign mapping is implied.
    """
    Ex = complex(d_vec_obs[0])
    Ey = complex(d_vec_obs[1])
    I = abs(Ex) ** 2 + abs(Ey) ** 2
    Q = abs(Ex) ** 2 - abs(Ey) ** 2
    U = 2.0 * float((Ex * np.conj(Ey)).real)
    V = 2.0 * float((Ex * np.conj(Ey)).imag)
    if I <= 1e-300:
        return {
            "I_directional": float(I),
            "Q": 0.0,
            "U": 0.0,
            "V": 0.0,
            "q_over_i": None,
            "u_over_i": None,
            "v_over_i": None,
            "linear_polarization_fraction": None,
            "circular_polarization_fraction": None,
        }
    return {
        "I_directional": float(I),
        "Q": float(Q),
        "U": float(U),
        "V": float(V),
        "q_over_i": float(Q / I),
        "u_over_i": float(U / I),
        "v_over_i": float(V / I),
        "linear_polarization_fraction": float(math.hypot(Q, U) / I),
        "circular_polarization_fraction": float(V / I),
    }


def compute_zeeman_result(
    atomic_system: HeIAtomicSystem | None = None,
    field_T: float = 0.0,
    *,
    magnetic_frame: Frame | None = None,
    observer_frame_object: Frame | None = None,
    line_of_sight_world: Iterable[float] | None = None,
    north_hint_world: Iterable[float] = (0.0, 0.0, 1.0),
    energies_cm_override: dict[float, float] | None = None,
    weak_field_mixing_tolerance: float = 1e-4,
    weak_field_shift_tolerance_fraction: float = 1e-2,
) -> "ZeemanResult":
    """Compute exact field-dressed Zeeman levels and E1 components.

    Parameters
    ----------
    atomic_system:
        Baseline M2-A HeI atomic system.
    field_T:
        Non-negative magnetic-field magnitude (tesla) along the quantization
        axis (z of ``magnetic_frame``).  Direction/orientation relative to the
        radiation is handled by the combined interface; this function computes
        the atomic transitions in the magnetic/quantization frame and, when an
        observer frame is supplied, projects dipoles onto that sky basis.
    magnetic_frame:
        Frame whose z axis is the magnetic quantization axis (default world).
    observer_frame_object:
        Optional observer sky frame (EQ-063a basis, z = propagation toward
        observer).  Alternatively supply ``line_of_sight_world`` and a
        ``north_hint_world``; then ``observer_frame()`` is constructed.
    """
    system = atomic_system or HeIAtomicSystem.load_default()
    B = _as_real_float(field_T, "field_T")
    if B < 0.0:
        raise ValidationError("field_T magnitude must be >= 0")
    if weak_field_mixing_tolerance <= 0.0 or weak_field_shift_tolerance_fraction <= 0.0:
        raise ValidationError("weak-field diagnostic tolerances must be > 0")
    mag_frame = magnetic_frame or Frame.world("quantization")
    if not isinstance(mag_frame, Frame):
        raise ValidationError("magnetic_frame must be a Frame")

    obs = observer_frame_object
    if obs is not None and line_of_sight_world is not None:
        raise ValidationError(
            "supply either observer_frame_object or line_of_sight_world, not both"
        )
    if obs is None and line_of_sight_world is not None:
        obs = observer_frame(
            line_of_sight_world, reference_north_world=north_hint_world
        )
    if obs is not None and not isinstance(obs, Frame):
        raise ValidationError("observer_frame_object must be a Frame")
    R_mag_to_obs = mag_frame.rotation_to(obs) if obs is not None else None

    lower = _field_dressed_term(
        system,
        "lower",
        B,
        energies_cm_override=None,
    )
    upper = _field_dressed_term(
        system,
        "upper",
        B,
        energies_cm_override=energies_cm_override,
    )
    sph, cart = _full_dipole_matrices(system)
    g_l = system.lande_g("lower", 1.0)
    weak_base = BOHR_MAGNETON.value * B / PLANCK_CONSTANT.value  # Hz

    # Zero-field branch labels for upper use override energies when supplied.
    upper_e0_cm = {
        st.J: (
            float(energies_cm_override[st.J])
            if energies_cm_override is not None
            else float(st.energy_cm)
        )
        for st in system.upper_states
    }
    for M, branch_states in upper["levels_by_M"].items():
        allowed = sorted(
            {float(st.J) for st in system.upper_states if abs(st.M - M) < 1e-9},
            key=lambda J: (upper_e0_cm[J], J),
        )
        for st in branch_states:
            bi = st["branch_index"]
            if bi < len(allowed):
                st["zero_field_J"] = float(allowed[bi])

    components: list[dict[str, Any]] = []
    max_mixing = 0.0
    max_shift_deviation_hz = 0.0
    max_abs_shift_hz = 0.0

    for M_l, lower_states in lower["levels_by_M"].items():
        for ls in lower_states:
            max_mixing = max(max_mixing, float(ls["mixing_fraction_non_dominant"]))
            c_l = _full_vector_from_dressed(system, "lower", ls)
            for M_u, upper_states in upper["levels_by_M"].items():
                q_float = float(M_u) - float(M_l)
                q = int(round(q_float))
                if abs(q_float - q) > 1e-8 or q not in (-1, 0, 1):
                    continue
                for us in upper_states:
                    max_mixing = max(
                        max_mixing, float(us["mixing_fraction_non_dominant"])
                    )
                    c_u = _full_vector_from_dressed(system, "upper", us)
                    Dq = sph[q]
                    amp_q = complex(c_u.conj() @ Dq @ c_l)
                    strength = float(abs(amp_q) ** 2)
                    # Cartesian dipole vector in the magnetic/quantization frame.
                    d_B = np.array(
                        [complex(c_u.conj() @ cart[i] @ c_l) for i in range(3)],
                        dtype=complex,
                    )
                    # Verify Cartesian norm equals the |q| strength (unitary
                    # basis conversion); tiny numerical residuals are retained.
                    cart_norm = float(np.sum(np.abs(d_B) ** 2))
                    if abs(cart_norm - strength) > 1e-8 * max(1.0, strength):
                        raise ValidationError(
                            "internal dipole spherical/Cartesian norm mismatch"
                        )
                    if strength < 1e-14:
                        # Keep tiny numerical zeros out of the component list;
                        # exact forbidden strengths are zero by selection rules.
                        continue
                    freq_exact = float(
                        (
                            float(us["physical_energy_J"])
                            - float(ls["physical_energy_J"])
                        )
                        / PLANCK_CONSTANT.value
                    )
                    zero_J_u = us["zero_field_J"]
                    if zero_J_u is None or zero_J_u not in system.transitions:
                        tr0 = system.transitions[float(us["dominant_basis_J_current"])]
                        zero_J_u = float(tr0.upper_J)
                    else:
                        tr0 = system.transitions[float(zero_J_u)]
                    # Lower zero-field J is 1 in the baseline 2^3S term.
                    zero_J_l = ls["zero_field_J"] or 1.0
                    base_freq = float(tr0.frequency_Hz)
                    # zero_J_u selects the reference zero-field transition
                    # frequency; M_u/M_l are the physical magnetic sublevels.
                    shift_weak = float(
                        weak_base
                        * (
                            system.lande_g("upper", float(zero_J_u)) * float(M_u)
                            - g_l * float(M_l)
                        )
                    )
                    freq_weak = base_freq + shift_weak
                    ref_transition_freq = float(tr0.frequency_Hz)
                    shift_exact_rel_ref = freq_exact - ref_transition_freq
                    deviation_hz = float(freq_exact - freq_weak)
                    max_shift_deviation_hz = max(
                        max_shift_deviation_hz, abs(deviation_hz)
                    )
                    max_abs_shift_hz = max(
                        max_abs_shift_hz, abs(shift_weak), abs(shift_exact_rel_ref)
                    )
                    pol = None
                    if R_mag_to_obs is not None:
                        d_obs = R_mag_to_obs @ d_B
                        pol = _dipole_stokes_from_vector(d_obs)
                        pol["dipole_vector_observer_frame_real"] = [
                            float(v.real) for v in d_obs
                        ]
                        pol["dipole_vector_observer_frame_imag"] = [
                            float(v.imag) for v in d_obs
                        ]
                    component = {
                        "transition_index": len(components),
                        "q": int(q),
                        "component_label": _PI_SIGMA_LABEL[q],
                        "M_lower": float(M_l),
                        "M_upper": float(M_u),
                        "lower_branch_index": int(ls["branch_index"]),
                        "upper_branch_index": int(us["branch_index"]),
                        "lower_zero_field_J": float(zero_J_l),
                        "upper_zero_field_J": float(zero_J_u),
                        "lower_current_dominant_J": float(
                            ls["dominant_basis_J_current"]
                        ),
                        "upper_current_dominant_J": float(
                            us["dominant_basis_J_current"]
                        ),
                        "lower_mixing_fraction_non_dominant": float(
                            ls["mixing_fraction_non_dominant"]
                        ),
                        "upper_mixing_fraction_non_dominant": float(
                            us["mixing_fraction_non_dominant"]
                        ),
                        "frequency_exact_hz": freq_exact,
                        "frequency_weak_field_reference_hz": float(freq_weak),
                        "frequency_difference_exact_minus_weak_hz": deviation_hz,
                        "wavelength_vacuum_exact_nm": float(
                            299792458.0 / freq_exact if freq_exact > 0 else float("nan")
                        ),
                        "shift_exact_from_zero_field_transition_hz": float(
                            shift_exact_rel_ref
                        ),
                        "shift_exact_from_zero_field_transition_MHz": float(
                            shift_exact_rel_ref / 1e6
                        ),
                        "shift_weak_field_hz": float(shift_weak),
                        "shift_weak_field_MHz": float(shift_weak / 1e6),
                        "shift_exact_minus_shift_weak_hz": float(deviation_hz),
                        "line_strength_upper_sublevel_normalized": strength,
                        "dipole_vector_quantization_frame_real": [
                            float(v.real) for v in d_B
                        ],
                        "dipole_vector_quantization_frame_imag": [
                            float(v.imag) for v in d_B
                        ],
                        "polarization": pol,
                    }
                    components.append(component)

    # Check total line strength per field-dressed upper state equals 1.
    total_by_upper: dict[tuple[float, int], float] = {}
    for comp in components:
        key = (float(comp["M_upper"]), int(comp["upper_branch_index"]))
        total_by_upper[key] = total_by_upper.get(key, 0.0) + float(
            comp["line_strength_upper_sublevel_normalized"]
        )
    strength_check_max_dev = max(
        (abs(v - 1.0) for v in total_by_upper.values()), default=0.0
    )
    if len(total_by_upper) != system.n_upper or strength_check_max_dev > 1e-8:
        raise ValidationError(
            "field-dressed line strength sum rule failed: "
            f"{len(total_by_upper)} upper states, max |sum-1|={strength_check_max_dev:.3e}"
        )

    # Weak-field validity: J-mixing and linear-shift deviation diagnostics.
    weak_valid_mixing = bool(max_mixing <= weak_field_mixing_tolerance)
    # Use relative shift deviation when field is large enough to have a
    # meaningful nonzero shift; at B=0 both exact and weak equal the zero-field
    # frequencies and deviations are numerical zero.
    weak_valid_shift = bool(
        B == 0.0
        or max_abs_shift_hz <= 1e-3  # numerical floor at essentially zero shift
        or max_shift_deviation_hz
        <= weak_field_shift_tolerance_fraction * max_abs_shift_hz
    )
    weak_field_valid = bool(weak_valid_mixing and weak_valid_shift)

    # Exact upper fine-structure mixing boundary (Paschen-Back scale) from
    # the adopted model: 2 mu_B B = h |nu_J1 - nu_J2|.
    delta_nu_21 = abs(
        system.transitions[1.0].frequency_Hz - system.transitions[2.0].frequency_Hz
    )
    B_fs_G = float(
        tesla_to_gauss(
            PLANCK_CONSTANT.value * delta_nu_21 / (2.0 * BOHR_MAGNETON.value)
        )
    )
    # Lower/upper level lifetime at zero field (diagnostic context).
    lifetimes_upper = {
        f"J={J:g}": float(1.0 / system.transitions[J].A_ul_s)
        for J in sorted(system.transitions)
    }
    warnings: list[str] = []
    if not weak_field_valid:
        warnings.append(
            "Weak-field linear Zeeman approximation is NOT valid at this field "
            f"(B={tesla_to_gauss(B):.6g} G, mixing={max_mixing:.3e}, "
            f"shift deviation fraction={max_shift_deviation_hz / max(max_abs_shift_hz, 1e-300):.3e}); "
            "only the exact field-dressed components are normative."
        )
    if B > 0.0 and tesla_to_gauss(B) > B_fs_G:
        warnings.append(
            f"B exceeds the upper-term fine-structure/Paschen-Back boundary "
            f"~{B_fs_G:.3f} G: J is not a good quantum number; weak-field "
            "J-resolved formulas must not be used."
        )
    warnings.append(
        "Exact H_B is within each LS term only; inter-term/configurations mixing "
        "is neglected in M2-A (higher-term/inter-term boundary not quantifiable "
        "from the two-term atomic model) and 3He hyperfine structure is omitted."
    )
    if B == 0.0:
        warnings.append(
            "At B=0 all field-dressed branches are pure zero-field J levels "
            "(aside from numerical degeneracies); no Zeeman splitting or Hanle precession occurs."
        )
    diagnostics = {
        "field_T": float(B),
        "field_G": float(tesla_to_gauss(B)),
        "quantization_frame": mag_frame.name,
        "observer_frame": None if obs is None else obs.name,
        "field_dressed_terms": {"lower": lower, "upper": upper},
        "weak_field_validity": {
            "valid": weak_field_valid,
            "mixing_valid": weak_valid_mixing,
            "shift_valid": weak_valid_shift,
            "max_mixing_fraction_non_dominant": float(max_mixing),
            "mixing_tolerance": float(weak_field_mixing_tolerance),
            "max_abs_weak_shift_hz": float(max_abs_shift_hz),
            "max_shift_deviation_hz": float(max_shift_deviation_hz),
            "shift_deviation_fraction": float(
                max_shift_deviation_hz / max(max_abs_shift_hz, 1e-300)
            ),
            "shift_tolerance_fraction": float(weak_field_shift_tolerance_fraction),
            "fine_structure_paschen_back_boundary_G": B_fs_G,
            "fine_structure_boundary_formula": "2 mu_B B = h |nu(J=1)-nu(J=2)| (weak-field J-mixing scale)",
        },
        "strength_sum_rule": {
            "upper_states_checked": int(len(total_by_upper)),
            "max_abs_sum_minus_one": float(strength_check_max_dev),
        },
        "component_count": int(len(components)),
        "polarization_convention": {
            "stokes": "EQ-063a: I=|Ex|^2+|Ey|^2, Q=|Ex|^2-|Ey|^2, U=2Re(Ex Ey*), V=2Im(Ex Ey*)",
            "observer_basis": "observer frame z = propagation toward observer, x = projected north hint, y = k x x, x cross y = k",
            "dipole_projection": "Ex,Ey are projections of the complex transition dipole vector onto the observer sky basis; diagnostic transition polarization only (no RT/Hazel sign calibration)",
            "q_labels": "q=M_u-M_l=-1 sigma_minus, 0 pi, +1 sigma_plus; labels do not by themselves fix Stokes V sign",
        },
        "levels_lifetimes_s": {
            "upper_radiative": lifetimes_upper,
            "lower_note": "metastable 2^3S; radiative lifetime is not the coherence time (see hanle.level_lifetimes)",
        },
        "missing_parameters": system.missing_parameter_names,
        "assumptions": [
            "Exact within-term LS H_B = mu_B B (g_L L_z + g_S S_z) diagonalized per M (EQ-017/EQ-020).",
            "Fine-structure energies from the NIST atomic model (or explicit HAZEL-comparison override).",
            "Transition strengths from the same LS/CG dipole blocks as the density-matrix SEE, normalized per upper magnetic sublevel.",
            "No inter-term/configuration mixing, no hyperfine structure, no 3He; baseline 4He I M2-A.",
            "Only E1 transitions with q=M_u-M_l=0,+/-1 are included; no line profile, opacity or radiative transfer is synthesized.",
        ],
    }
    return ZeemanResult(
        schema_version=ZEEMAN_SCHEMA_VERSION,
        calculation_date=ZEEMAN_CALCULATION_DATE,
        atomic_model_id=system.model_id,
        system_id=system.system_id,
        field_T=float(B),
        field_G=float(tesla_to_gauss(B)),
        components=components,
        diagnostics=diagnostics,
        warnings=warnings,
        energies_cm_override_used=energies_cm_override is not None,
    )


def compute_weak_field_zeeman_components(
    atomic_system: HeIAtomicSystem | None = None,
    field_T: float = 0.0,
    *,
    require_valid: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    """Explicitly request the weak-field linear Zeeman component list.

    With ``require_valid=True`` (default), raises
    :class:`WeakFieldApproximationError` when the field lies outside the
    adiabatic/J-mixing validity window diagnosed by the exact solver.
    """
    zr = compute_zeeman_result(atomic_system, field_T, **kwargs)
    validity = zr.diagnostics["weak_field_validity"]
    if require_valid and not validity["valid"]:
        raise WeakFieldApproximationError(
            "weak-field Zeeman approximation requested outside its validity "
            f"window at B={zr.field_G:g} G (max mixing "
            f"{validity['max_mixing_fraction_non_dominant']:.3e}; "
            f"shift deviation fraction {validity['shift_deviation_fraction']:.3e})",
            # WeakFieldApproximationError inherits PhysicsError not with details init;
            # attach diagnostics below via exception args? Add attribute safely.
        )
    weak_components = []
    for comp in zr.components:
        weak_components.append(
            {
                "q": comp["q"],
                "component_label": comp["component_label"],
                "M_lower": comp["M_lower"],
                "M_upper": comp["M_upper"],
                "upper_zero_field_J": comp["upper_zero_field_J"],
                "lower_zero_field_J": comp["lower_zero_field_J"],
                "frequency_weak_field_hz": comp["frequency_weak_field_reference_hz"],
                "shift_weak_field_hz": comp["shift_weak_field_hz"],
                "line_strength_weak_field_approximation": comp[
                    "line_strength_upper_sublevel_normalized"
                ],
                "polarization": comp["polarization"],
            }
        )
    return {
        "field_T": zr.field_T,
        "field_G": zr.field_G,
        "weak_field_valid": validity["valid"],
        "weak_field_validity": validity,
        "components": weak_components,
        "diagnostics": zr.diagnostics,
        "warnings": zr.warnings,
    }


@dataclass
class ZeemanResult:
    schema_version: str
    calculation_date: str
    atomic_model_id: str
    system_id: str
    field_T: float
    field_G: float
    components: list[dict[str, Any]]
    diagnostics: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    energies_cm_override_used: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "calculation_date": self.calculation_date,
            "atomic_model": {
                "identifier": self.atomic_model_id,
                "system_id": self.system_id,
            },
            "field_T": self.field_T,
            "field_G": self.field_G,
            "components": self.components,
            "diagnostics": self.diagnostics,
            "warnings": list(self.warnings),
            "energies_cm_override_used": bool(self.energies_cm_override_used),
        }
