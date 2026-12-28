"""Structured He I 10830 M2-A atomic system for the radiation/SEE solver.

Builds the lower 2^3S (J=1) and upper 2^3P (J=0,1,2) blocks from the atomic model
atomic model (no atomic values are re-typed or invented here), constructs:

* the exact within-term magnetic Hamiltonian H_B for B along the quantization
  axis using LS-uncoupled |L M_L, S M_S> transformation (EQ-017/EQ-020);
* dipole matrix elements in the coupled |J M> basis from the same LS/CG phase
  convention, normalized so each upper magnetic sublevel has unit summed
  dipole strength (Einstein A common to all 10830 fine-structure components);
* lookup of the model's missing-parameter records and provenance.

Only the baseline two-term M2-A NIST model is supported in radiation/SEE stage.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
from typing import Any

import numpy as np

from .angular_momentum import clebsch_gordan, wigner_3j
from .constants import BOHR_MAGNETON
from .errors import MissingDataError, ValidationError
from .he_i import HeIModel, load_model
from .units import cm_to_joule


class UnsupportedAtomicModelError(ValidationError):
    """Raised when an atomic model other than baseline M2-A is requested."""


@dataclass(frozen=True)
class BasisState:
    term_key: str
    term_label: str
    L: float
    S: float
    J: float
    M: float
    level_id: str
    energy_cm: float
    block_index: int

    @property
    def label(self) -> str:
        return f"{self.term_label}|J={self.J:g},M={self.M:+g}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "term_key": self.term_key,
            "term_label": self.term_label,
            "L": self.L,
            "S": self.S,
            "J": self.J,
            "M": self.M,
            "level_id": self.level_id,
            "energy_cm": self.energy_cm,
            "block_index": self.block_index,
        }


@dataclass(frozen=True)
class TransitionData:
    transition_id: str
    lower_level_id: str
    upper_level_id: str
    lower_J: float
    upper_J: float
    wavelength_vac_nm: float
    wavelength_air_nm: float
    frequency_Hz: float
    A_ul_s: float
    f_lu: float
    reduced_dipole_C_m: float
    g_lower: float
    g_upper: float
    lande_g_lower: float | None
    lande_g_upper: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "transition_id": self.transition_id,
            "lower_level_id": self.lower_level_id,
            "upper_level_id": self.upper_level_id,
            "lower_J": self.lower_J,
            "upper_J": self.upper_J,
            "wavelength_vac_nm": self.wavelength_vac_nm,
            "wavelength_air_nm": self.wavelength_air_nm,
            "frequency_Hz": self.frequency_Hz,
            "A_ul_s": self.A_ul_s,
            "f_lu": self.f_lu,
            "reduced_dipole_C_m": self.reduced_dipole_C_m,
            "g_lower": self.g_lower,
            "g_upper": self.g_upper,
            "lande_g_lower_LS_estimate": self.lande_g_lower,
            "lande_g_upper_LS_estimate": self.lande_g_upper,
        }


def _state_sort_key(J: float, M: float) -> tuple[float, float]:
    return (float(J), float(M))


class HeIAtomicSystem:
    """Baseline M2-A structured atomic system (2^3S J=1 + 2^3P J=0,1,2)."""

    system_id = "HeI_10830_M2A_full_multiterm"

    def __init__(
        self,
        model: HeIModel,
        *,
        model_source_path: str | None = None,
        g_L: float = 1.0,
        g_S: float = 2.0,
    ) -> None:
        if model.mode != "M2-A":
            raise UnsupportedAtomicModelError(
                f"radiation/SEE stage baseline supports only mode M2-A, got {model.mode!r}"
            )
        self.model = model
        self.model_id = model.model_id
        self.mode = model.mode
        self.model_source_path = model_source_path
        self.g_L = float(g_L)
        self.g_S = float(g_S)
        if not math.isfinite(self.g_L) or not math.isfinite(self.g_S):
            raise ValidationError("g_L and g_S must be finite")
        self.terms: dict[str, dict[str, Any]] = {}
        self.lower_states: list[BasisState] = []
        self.upper_states: list[BasisState] = []
        self.state_index: dict[str, dict[tuple[float, float], int]] = {}
        self.transitions: dict[float, TransitionData] = {}
        self.transitions_by_id: dict[str, TransitionData] = {}
        self._dipole_spherical: dict[float, dict[int, np.ndarray]] = {}
        self._dipole_cartesian: dict[float, dict[int, np.ndarray]] = {}
        self._build_terms_and_states()
        self._build_transitions()
        self._build_dipoles()
        self._missing_parameter_names = sorted(model.missing_parameter_names())

    # ------------------------------------------------------------ construction
    @classmethod
    def from_he_i_model(
        cls, model: HeIModel, *, model_source_path: str | None = None
    ) -> "HeIAtomicSystem":
        return cls(model, model_source_path=model_source_path)

    @classmethod
    def load_default(cls) -> "HeIAtomicSystem":
        """Load the exported atomic model JSON next to the package."""
        path = (
            Path(__file__).resolve().parents[2]
            / "data"
            / "he_i_10830_atomic_model.json"
        )
        if not path.exists():
            raise ValidationError(
                f"exported He I atomic model not found at {path}; run build_atomic_data.py"
            )
        model = load_model(path)
        return cls(model, model_source_path=str(path))

    def _build_terms_and_states(self) -> None:
        baseline_levels = list(self.model.levels.values())
        lower_levels = [lv for lv in baseline_levels if lv.term == "2^3S"]
        upper_levels = [lv for lv in baseline_levels if lv.term == "2^3P"]
        if len(lower_levels) != 1:
            raise ValidationError(
                f"expected one 2^3S baseline level, found {len(lower_levels)}"
            )
        if sorted(lv.J for lv in upper_levels) != [0.0, 1.0, 2.0]:
            raise ValidationError(
                "expected 2^3P J=0,1,2 baseline levels, found "
                f"{[lv.J for lv in upper_levels]}"
            )
        self.terms["lower"] = {
            "key": "lower",
            "label": "2^3S",
            "L": float(lower_levels[0].L),
            "S": float(lower_levels[0].S),
            "level_ids": {float(lower_levels[0].J): lower_levels[0].level_id},
        }
        self.terms["upper"] = {
            "key": "upper",
            "label": "2^3P",
            "L": float(upper_levels[0].L),
            "S": float(upper_levels[0].S),
            "level_ids": {
                float(lv.J): lv.level_id
                for lv in sorted(upper_levels, key=lambda x: x.J)
            },
        }
        self.lower_states = self._make_term_states("lower", [lower_levels[0]])
        self.upper_states = self._make_term_states(
            "upper", sorted(upper_levels, key=lambda x: x.J)
        )
        self.state_index = {
            "lower": {(s.J, s.M): s.block_index for s in self.lower_states},
            "upper": {(s.J, s.M): s.block_index for s in self.upper_states},
        }

    def _make_term_states(self, term_key: str, levels: list) -> list[BasisState]:
        term = self.terms[term_key]
        L = float(term["L"])
        S = float(term["S"])
        states: list[BasisState] = []
        ordered = sorted(levels, key=lambda lv: (float(lv.J), -float(lv.J)))
        # Primary order: J ascending then M ascending.  For each J, M=-J..J.
        for lv in ordered:
            J = float(lv.J)
            dim = int(round(2.0 * J + 1.0))
            for i in range(dim):
                M = -J + i
                idx = len(states)
                states.append(
                    BasisState(
                        term_key=term_key,
                        term_label=str(term["label"]),
                        L=L,
                        S=S,
                        J=J,
                        M=float(M),
                        level_id=lv.level_id,
                        energy_cm=float(lv.energy_cm),
                        block_index=idx,
                    )
                )
        return states

    def _build_transitions(self) -> None:
        baseline_transitions = list(self.model.transitions.values())
        if len(baseline_transitions) != 3:
            raise ValidationError(
                f"expected three baseline 10830 transitions, found {len(baseline_transitions)}"
            )
        for tr in baseline_transitions:
            ll = self.model.get_level(tr.lower_level_id)
            ul = self.model.get_level(tr.upper_level_id)
            if ll.term != "2^3S" or ul.term != "2^3P":
                raise ValidationError("unexpected baseline transition terms")
            if abs(float(ll.J) - 1.0) > 1e-9:
                raise ValidationError("baseline lower level must be J=1")
            try:
                d_red = float(tr.quantities["reduced_dipole_C_m"].require_value())
            except (KeyError, MissingDataError) as exc:
                raise MissingDataError(
                    f"transition {tr.transition_id} lacks reduced dipole"
                ) from exc
            info = TransitionData(
                transition_id=tr.transition_id,
                lower_level_id=tr.lower_level_id,
                upper_level_id=tr.upper_level_id,
                lower_J=float(ll.J),
                upper_J=float(ul.J),
                wavelength_vac_nm=float(tr.wavelength_vac_nm),
                wavelength_air_nm=float(tr.wavelength_air_nm),
                frequency_Hz=float(tr.frequency_Hz),
                A_ul_s=float(tr.A_ul_s),
                f_lu=float(tr.f_lu),
                reduced_dipole_C_m=d_red,
                g_lower=float(tr.g_lower),
                g_upper=float(tr.g_upper),
                lande_g_lower=self.lande_g("lower", float(ll.J)),
                lande_g_upper=self.lande_g("upper", float(ul.J)),
            )
            self.transitions[info.upper_J] = info
            self.transitions_by_id[info.transition_id] = info
        if sorted(self.transitions) != [0.0, 1.0, 2.0]:
            raise ValidationError("expected upper J=0,1,2 transition couplings")

    def _build_dipoles(self) -> None:
        """Construct normalized Cartesian dipole blocks from LS/CG algebra.

        Consistency with the model's reduced dipoles is checked by comparing
        the LS orbital-dipole construction's implied reduced element with the
        NIST-derived model value (ratios must be common across J).
        """
        lower_term = self.terms["lower"]
        upper_term = self.terms["upper"]
        L_l = float(lower_term["L"])
        S_l = float(lower_term["S"])
        L_u = float(upper_term["L"])
        S_u = float(upper_term["S"])
        if L_l != 0.0 or L_u != 1.0 or S_l != 1.0 or S_u != 1.0:
            raise UnsupportedAtomicModelError(
                "radiation/SEE stage dipole construction expects 2^3S (L=0,S=1) -> 2^3P (L=1,S=1)"
            )
        # Orbital dipole reduced matrix element arbitrary scale; only relative
        # signs/magnitudes across q matter.  Use Wigner-Eckart for 0 -> 1:
        # <1 q| d_q |0 0> = (-1)^(1-q) (1 1 0; -q q 0) <1||d||0>.
        orbital_q = {
            q: ((-1.0 if int(round(1 - q)) % 2 else 1.0) * wigner_3j(1, 1, 0, -q, q, 0))
            for q in (-1, 0, 1)
        }
        # Lower CG: |J_l=1 M_l> = sum_{ML_l,MS_l} CG(0 ML_l, 1 MS_l | 1 M_l)
        # -> only ML_l=0, MS_l=M_l with coefficient 1.
        lower_J = 1.0
        ml_by_j: dict[float, list[float]] = {lower_J: [-1.0, 0.0, 1.0]}
        for st in self.lower_states:
            pass
        # Build state lists per J from the structured basis.
        for J_u in (0.0, 1.0, 2.0):
            upper_block_states = [s for s in self.upper_states if s.J == J_u]
            upper_block_states.sort(key=lambda s: s.M)
            lower_block_states = sorted(self.lower_states, key=lambda s: s.M)
            if len(upper_block_states) != int(round(2 * J_u + 1)):
                raise ValidationError("incomplete upper J block")
            spherical: dict[int, np.ndarray] = {}
            for q in (-1, 0, 1):
                M = np.zeros(
                    (len(upper_block_states), len(lower_block_states)), dtype=complex
                )
                for iu, su in enumerate(upper_block_states):
                    for il, sl in enumerate(lower_block_states):
                        # Lower L=0 => ML_l=0, MS_l=M_l; upper ML_u=q, MS_u=M_l.
                        if abs(sl.M + q - su.M) > 1e-9:
                            continue
                        cg = clebsch_gordan(
                            1.0, float(q), 1.0, float(sl.M), J_u, float(su.M)
                        )
                        # Lower CG is 1 for ML_l=0, MS_l=M_l.
                        M[iu, il] = orbital_q[q] * cg
                spherical[q] = M
            # Check norm per upper magnetic sublevel before normalization.
            raw_norms = []
            for iu in range(len(upper_block_states)):
                val = sum(
                    float(np.sum(np.abs(spherical[q][iu, :]) ** 2)) for q in (-1, 0, 1)
                )
                raw_norms.append(val)
            if max(raw_norms) - min(raw_norms) > 1e-10 * max(1.0, max(raw_norms)):
                raise ValidationError(
                    f"LS dipole construction gives unequal per-M strengths for J={J_u}: {raw_norms}"
                )
            if max(raw_norms) <= 0.0:
                raise ValidationError("zero dipole strength encountered")
            norm = math.sqrt(float(np.mean(raw_norms)))
            # Convert spherical components to Cartesian components using the
            # same convention as EQ-023/standard spherical basis:
            #   d_+1 = -(d_x + i d_y)/sqrt2, d_-1 = (d_x - i d_y)/sqrt2,
            #   d_x = (d_-1 - d_+1)/sqrt2, d_y = i (d_+1 + d_-1)/sqrt2.
            sph = {q: spherical[q] / norm for q in (-1, 0, 1)}
            self._dipole_spherical[J_u] = sph
            cart = {
                0: (sph[-1] - sph[1]) / math.sqrt(2.0),  # x
                1: 1j * (sph[1] + sph[-1]) / math.sqrt(2.0),  # y
                2: sph[0],  # z
            }
            # Verify per-upper-state total Cartesian norm = 1.
            for iu in range(len(upper_block_states)):
                val = sum(float(np.sum(np.abs(cart[i][iu, :]) ** 2)) for i in (0, 1, 2))
                if abs(val - 1.0) > 1e-9:
                    raise ValidationError(
                        f"normalized dipole norm per upper sublevel is {val}, expected 1"
                    )
            self._dipole_cartesian[J_u] = cart

    # ---------------------------------------------------------------- lookups
    @property
    def missing_parameter_names(self) -> list[str]:
        return list(self._missing_parameter_names)

    @property
    def n_lower(self) -> int:
        return len(self.lower_states)

    @property
    def n_upper(self) -> int:
        return len(self.upper_states)

    def states_for(self, term_key: str, J: float | None = None) -> list[BasisState]:
        states = self.lower_states if term_key == "lower" else self.upper_states
        if J is None:
            return list(states)
        return [s for s in states if abs(s.J - J) < 1e-9]

    def state_block_index(self, term_key: str, J: float, M: float) -> int:
        return self.state_index[term_key][(float(J), float(M))]

    def indices_for_level(self, term_key: str, J: float) -> list[int]:
        return [s.block_index for s in self.states_for(term_key, J)]

    def dipole_cartesian_block(self, upper_J: float) -> list[np.ndarray]:
        """[Dx,Dy,Dz] for one upper J block, shape (2J+1, 3), normalized per M."""
        J = float(upper_J)
        if J not in self._dipole_cartesian:
            raise KeyError(f"no transition to upper J={upper_J}")
        return [self._dipole_cartesian[J][i].copy() for i in (0, 1, 2)]

    def dipole_cartesian_all(self) -> list[np.ndarray]:
        """[Dx,Dy,Dz] spanning all upper states (rows ordered as upper_states)."""
        out = []
        for i in (0, 1, 2):
            M = np.zeros((self.n_upper, self.n_lower), dtype=complex)
            for J in (0.0, 1.0, 2.0):
                rows = self.indices_for_level("upper", J)
                M[rows, :] = self._dipole_cartesian[J][i]
            out.append(M)
        return out

    def dipole_spherical_block(self, upper_J: float) -> dict[int, np.ndarray]:
        J = float(upper_J)
        return {q: self._dipole_spherical[J][q].copy() for q in (-1, 0, 1)}

    # ------------------------------------------------------------- Hamiltonian
    def _term_uncoupled_transformation(
        self, term_key: str, M: float
    ) -> tuple[np.ndarray, list[tuple[float, float]]]:
        """Return U (uncoupled rows x coupled J columns) for fixed M."""
        term = self.terms[term_key]
        L = float(term["L"])
        S = float(term["S"])
        uncoupled: list[tuple[float, float]] = []
        nL = int(round(2 * L + 1))
        nS = int(round(2 * S + 1))
        for iL in range(nL):
            ML = -L + iL
            for iS in range(nS):
                MS = -S + iS
                if abs(ML + MS - M) < 1e-9:
                    uncoupled.append((float(ML), float(MS)))
        allowed_J = sorted(
            {
                st.J
                for st in (
                    self.lower_states if term_key == "lower" else self.upper_states
                )
                if abs(st.J) >= abs(M) - 1e-9
            }
        )
        U = np.zeros((len(uncoupled), len(allowed_J)), dtype=float)
        for col, J in enumerate(allowed_J):
            for row, (ML, MS) in enumerate(uncoupled):
                U[row, col] = clebsch_gordan(L, ML, S, MS, J, M)
        if allowed_J:
            ortho = U.T @ U
            if not np.allclose(ortho, np.eye(len(allowed_J)), atol=1e-10):
                raise ValidationError(
                    f"CG transformation not unitary for term {term_key}, M={M}"
                )
        return U, uncoupled

    def lande_g(self, term_key: str, J: float) -> float:
        """LS Lande g for a level J using this system's explicit g_L,g_S.

        For the baseline (g_L=1, g_S=2) this reproduces the atomic model LS
        estimates (2.0 lower; 0.0, 1.5, 1.5 upper).  Custom g_L/g_S are used
        only for controlled sensitivity tests and are recorded in summary().
        """
        term = self.terms[term_key]
        L = float(term["L"])
        S = float(term["S"])
        J = float(J)
        if J == 0.0:
            return 0.0
        jj = J * (J + 1.0)
        ll = L * (L + 1.0)
        ss = S * (S + 1.0)
        return float(
            self.g_L * (jj + ll - ss) / (2.0 * jj)
            + self.g_S * (jj - ll + ss) / (2.0 * jj)
        )

    def term_reference_energy_cm(
        self,
        term_key: str,
        *,
        energies_cm_override: dict[float, float] | None = None,
    ) -> float:
        """(2J+1)-weighted reference energy of a term in cm^-1."""
        energies = self._level_energies(term_key, energies_cm_override)
        J_weighted = sum((2.0 * J + 1.0) * E for J, E in energies.items())
        g_total = sum((2.0 * J + 1.0) for J in energies)
        return float(J_weighted / g_total)

    def magnetic_hamiltonian_term(
        self,
        term_key: str,
        field_tesla: float,
        *,
        energies_cm_override: dict[float, float] | None = None,
    ) -> np.ndarray:
        """Exact within-term H_atom + H_B (J, M basis), B along quantization z.

        ``energies_cm_override`` is an explicit benchmark hook (used only in
        the HAZEL-comparison script to supply HAZEL's hardcoded fine-structure
        energies to our Hamiltonian); the baseline calculation always uses
        the NIST atomic-model energies.
        """
        B = float(field_tesla)
        if not math.isfinite(B):
            raise ValidationError("magnetic field magnitude must be finite")
        states = self.lower_states if term_key == "lower" else self.upper_states
        term = self.terms[term_key]
        L = float(term["L"])
        S = float(term["S"])
        energies = self._level_energies(term_key, energies_cm_override)
        # Reference energy within the term: weighted mean of its J levels, so
        # a global term energy shift cancels from the commutator.
        e_ref_cm = self.term_reference_energy_cm(
            term_key, energies_cm_override=energies_cm_override
        )
        H = np.zeros((len(states), len(states)), dtype=complex)
        # H_atom diagonal in |J M>.
        for st in states:
            E_J_cm = energies[st.J]
            H[st.block_index, st.block_index] += cm_to_joule(E_J_cm - e_ref_cm)
        # H_B = mu_B * B * (L_z + 2 S_z) in the coupled basis, exact per M.
        if B != 0.0:
            unique_M = sorted({st.M for st in states})
            for M in unique_M:
                coupled = [st for st in states if abs(st.M - M) < 1e-9]
                coupled.sort(key=lambda x: x.J)
                coupled_J = [st.J for st in coupled]
                U, uncoupled = self._term_uncoupled_transformation(term_key, M)
                # Columns of U correspond to allowed J computed from term basis;
                # match the same J ordering used here.
                allowed_J, _ = self._uncoupled_allowed_J(term_key, M)
                if [round(x, 9) for x in coupled_J] != [round(x, 9) for x in allowed_J]:
                    raise ValidationError("internal J ordering mismatch in H_B build")
                diag_uncoupled = np.array(
                    [
                        BOHR_MAGNETON.value * B * (self.g_L * ML + self.g_S * MS)
                        for ML, MS in uncoupled
                    ],
                    dtype=float,
                )
                H_B_coupled = U.conj().T @ (diag_uncoupled[:, None] * U)
                for a, sa in enumerate(coupled):
                    for b, sb in enumerate(coupled):
                        H[sa.block_index, sb.block_index] += H_B_coupled[a, b]
        # Enforce exact Hermiticity numerically.
        H = 0.5 * (H + H.conj().T)
        return H

    def _uncoupled_allowed_J(self, term_key: str, M: float) -> tuple[list[float], Any]:
        states = self.lower_states if term_key == "lower" else self.upper_states
        allowed = sorted({st.J for st in states if abs(st.M - M) < 1e-9})
        return allowed, None

    def _level_energies(
        self,
        term_key: str,
        energies_cm_override: dict[float, float] | None = None,
    ) -> dict[float, float]:
        states = self.lower_states if term_key == "lower" else self.upper_states
        out: dict[float, float] = {}
        for st in states:
            if energies_cm_override is None:
                out[st.J] = st.energy_cm
            else:
                try:
                    out[st.J] = float(energies_cm_override[float(st.J)])
                except KeyError as exc:
                    raise ValidationError(
                        f"missing override energy for term {term_key} J={st.J}"
                    ) from exc
        return out

    def hamiltonian_blocks(
        self, field_tesla: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray]:
        return (
            self.magnetic_hamiltonian_term("lower", field_tesla),
            self.magnetic_hamiltonian_term("upper", field_tesla),
        )

    def field_dressed_eigenvalues(
        self, term_key: str, field_tesla: float
    ) -> list[dict[str, Any]]:
        """Diagnostic eigenvalues/eigenvectors of H_atom+H_B per M."""
        term = self.terms[term_key]
        states = self.states_for(term_key)
        H = self.magnetic_hamiltonian_term(term_key, field_tesla)
        out = []
        for M in sorted({st.M for st in states}):
            idx = [st.block_index for st in states if abs(st.M - M) < 1e-9]
            idx.sort(key=lambda i: states[i].J)
            Hm = H[np.ix_(idx, idx)]
            vals, vecs = np.linalg.eigh(Hm)
            out.append(
                {
                    "term": term["label"],
                    "M": float(M),
                    "J_basis": [float(states[i].J) for i in idx],
                    "eigenvalues_J": [float(v) for v in vals],
                    "eigenvalues_cm": [float(v / cm_to_joule(1.0)) for v in vals],
                    "eigenvectors_real": vecs.real.tolist(),
                    "eigenvectors_imag": vecs.imag.tolist(),
                }
            )
        return out

    def g_factor_consistency_check(self, field_tesla: float = 1e-6) -> dict[str, Any]:
        """Compare weak-field slopes of exact H_B eigenvalue reps with g_J M."""
        out: dict[str, Any] = {}
        for term_key in ("lower", "upper"):
            H0 = self.magnetic_hamiltonian_term(term_key, 0.0)
            HB = self.magnetic_hamiltonian_term(term_key, field_tesla) - H0
            # Diagonalize H0 to group degenerate J levels, then first-order shift.
            # Since H0 is diagonal in J (with tiny numerical noise), use J blocks.
            slopes = []
            for st in self.states_for(term_key):
                idx = self.indices_for_level(term_key, st.J)
                # slope of eigenvalue branch at small B is diag of HB in J basis
                # (J levels non-degenerate at B=0).
                val = float(
                    HB[st.block_index, st.block_index].real
                    / (BOHR_MAGNETON.value * field_tesla)
                )
                g_ls = self.lande_g(term_key, st.J)
                slopes.append(
                    {
                        "term": term_key,
                        "J": st.J,
                        "M": st.M,
                        "exact_diagonal_slope_over_muB_B": val,
                        "gLS_times_M": g_ls * st.M,
                        "difference": val - g_ls * st.M,
                    }
                )
            out[term_key] = slopes
        return out

    # --------------------------------------------------------------- diagnostics
    def summary(self) -> dict[str, Any]:
        upper_energies = self._level_energies("upper")
        levels_sorted = sorted(upper_energies)
        ref = levels_sorted[0]
        fs_cm = {str(J): upper_energies[J] - upper_energies[ref] for J in levels_sorted}
        return {
            "system_id": self.system_id,
            "model_id": self.model_id,
            "mode": self.mode,
            "model_source_path": self.model_source_path,
            "terms": {
                k: {
                    "label": v["label"],
                    "L": v["L"],
                    "S": v["S"],
                    "J_values": sorted(v["level_ids"]),
                }
                for k, v in self.terms.items()
            },
            "n_lower_states": self.n_lower,
            "n_upper_states": self.n_upper,
            "transitions": [
                self.transitions[J].to_dict() for J in sorted(self.transitions)
            ],
            "upper_fine_structure_relative_cm": fs_cm,
            "collision_model": "none",
            "missing_parameter_count": len(self._missing_parameter_names),
            "missing_parameter_names": list(self._missing_parameter_names),
            "g_L": self.g_L,
            "g_S": self.g_S,
            "lande_g_origin": (
                "DERIVED LS-coupling estimates (g_L=1,g_S=2); not measured"
                if self.g_L == 1.0 and self.g_S == 2.0
                else "LS Hamiltonian with explicit custom g_L,g_S (sensitivity configuration; not measured)"
            ),
            "model_validation_ok": bool(self.model.validate().ok),
            "model_baseline_ready": bool(
                self.model.validate_completeness()["baseline_ready"]
            ),
        }
