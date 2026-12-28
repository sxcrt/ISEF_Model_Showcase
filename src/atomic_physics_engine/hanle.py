"""Hanle-effect diagnostics and coherent-relaxation scales (magnetic/collision stage).

The normative Hanle calculation is the full density-matrix SEE of radiation/SEE stage:
the magnetic Hamiltonian enters the Liouville commutator, coherences precess
and couple across magnetic sublevels, and the steady-state source/relaxation
terms are retained.  The closed-form Eq. (EQ-043)/(EQ-044)/(EQ-045) formulas
in this module are explicitly *diagnostics and validation anchors*, not a
substitute for the SEE.

This module provides:

* atomic-level lifetimes and effective coherence-relaxation-rate bookkeeping
  (EQ-042/EQ-046), with every component and missing term recorded;
* critical Hanle fields for every relevant level/rank/Q (EQ-045);
* Hanle regime classification (weak/intermediate/saturated) using explicit
  dimensionless diagnostic thresholds;
* depolarization and alignment-plane rotation diagnostics comparing the full
  SEE at B with a zero-field reference in the same frame.
"""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Any, Iterable

import numpy as np

from .atomic_system import HeIAtomicSystem
from .constants import (
    BOHR_MAGNETON,
    PLANCK_CONSTANT,
    REDUCED_PLANCK_CONSTANT,
)
from .coordinates import Frame
from .errors import ValidationError
from .radiation_field import RadiationField
from .statistical_equilibrium import (
    SEESolverSettings,
    StatisticalEquilibriumResult,
    weighted_transition_frequency,
)
from .units import tesla_to_gauss


@lru_cache(maxsize=1)
def _default_collision_catalog():
    from .collisions import load_acquired_collision_catalog

    return load_acquired_collision_catalog()


def _upper_level_energies_cm(
    system: HeIAtomicSystem, term_key: str
) -> dict[float, float]:
    energies: dict[float, float] = {}
    for st in system.states_for(term_key):
        energies[st.J] = st.energy_cm
    return energies


def level_lifetimes(
    atomic_system: HeIAtomicSystem | None = None,
    *,
    include_metastable_m1: bool = True,
) -> dict[str, Any]:
    """Atomic-level lifetimes from adopted A values and acquired A31.

    Upper 2^3P_J lifetimes are tau=1/A_ul from the NIST model (common
    A=1.0216e7 s^-1).  The lower 2^3S_1 metastable M1 lifetime uses the
    acquired Oklopcic & Hirata (2018) value A31=1.272e-4 s^-1 (Drake 1971)
    and is explicitly distinguished from the much shorter radiative-pumping
    coherence time.
    """
    system = atomic_system or HeIAtomicSystem.load_default()
    out: dict[str, Any] = {
        "upper": {},
        "lower": {},
        "note": (
            "Upper 2^3P lifetimes are radiative lifetimes 1/A_ul. The lower "
            "2^3S_1 level is metastable; its M1 radiative lifetime is not the "
            "Hanle coherence time, which is set by radiative pumping and "
            "depopulation/collision channels (EQ-046)."
        ),
    }
    for J in sorted(system.transitions):
        tr = system.transitions[J]
        out["upper"][f"J={J:g}"] = {
            "term": "2^3P",
            "J": float(J),
            "A_ul_s-1": float(tr.A_ul_s),
            "lifetime_s": float(1.0 / tr.A_ul_s),
            "source": "NIST A_ul in packaged atomic model",
        }
    if include_metastable_m1:
        try:
            cat = _default_collision_catalog()
            rec = cat.get("A31_M1_radiative_decay")
            if rec.missing or rec.value_si is None:
                raise ValueError("missing")
            A31 = float(rec.value_si)
            out["lower"] = {
                "term": "2^3S",
                "J": 1.0,
                "A_M1_s-1": A31,
                "metastable_lifetime_s": float(1.0 / A31),
                "source": rec.source,
                "quality": rec.quality,
                "provenance_status": rec.raw_status,
                "note": "M1 decay rate quoted by OH18 from Drake (1971); not a collision rate.",
            }
        except Exception as exc:  # pragma: no cover - provenance failure path
            out["lower"] = {
                "term": "2^3S",
                "J": 1.0,
                "A_M1_s-1": None,
                "metastable_lifetime_s": None,
                "status": "MISSING / unavailable",
                "error": str(exc),
            }
    else:
        out["lower"] = {
            "term": "2^3S",
            "J": 1.0,
            "A_M1_s-1": None,
            "metastable_lifetime_s": None,
            "status": "excluded explicitly by include_metastable_m1=False",
        }
    return out


def radiative_pumping_rate_lower_s_inv(
    radiation: RadiationField,
    atomic_system: HeIAtomicSystem | None = None,
    *,
    settings: SEESolverSettings | None = None,
) -> dict[str, Any]:
    """Lower-level 10830 radiative pumping rate EQ-012/EQ-046."""
    if not isinstance(radiation, RadiationField):
        raise ValidationError("radiation must be a RadiationField")
    system = atomic_system or HeIAtomicSystem.load_default()
    settings = settings or SEESolverSettings()
    g_l = 3.0
    terms = []
    rate = 0.0
    if settings.radiation_coupling_mode == "flat_multiplet":
        nu_ref = (
            float(settings.reference_frequency_hz)
            if settings.reference_frequency_hz is not None
            else weighted_transition_frequency(system)
        )
        nbar = float(radiation.tensors_at(nu_ref).nbar)
        for J in sorted(system.transitions):
            tr = system.transitions[J]
            contribution = (tr.g_upper / g_l) * tr.A_ul_s * nbar
            rate += contribution
            terms.append(
                {
                    "J": float(J),
                    "frequency_hz": nu_ref,
                    "nbar": nbar,
                    "A_ul_s-1": float(tr.A_ul_s),
                    "g_u_over_g_l": float(tr.g_upper / g_l),
                    "rate_s-1": float(contribution),
                }
            )
        mode = "flat_multiplet"
    elif settings.radiation_coupling_mode == "per_transition":
        for J in sorted(system.transitions):
            tr = system.transitions[J]
            nbar = float(radiation.tensors_at(tr.frequency_Hz).nbar)
            contribution = (tr.g_upper / g_l) * tr.A_ul_s * nbar
            rate += contribution
            terms.append(
                {
                    "J": float(J),
                    "frequency_hz": float(tr.frequency_Hz),
                    "nbar": nbar,
                    "A_ul_s-1": float(tr.A_ul_s),
                    "g_u_over_g_l": float(tr.g_upper / g_l),
                    "rate_s-1": float(contribution),
                }
            )
        mode = "per_transition"
    else:  # guarded by SEESolverSettings validation
        raise ValidationError("unsupported radiation coupling mode")
    return {
        "rate_s_inv": float(rate),
        "formula": "sum_J (g_u/g_l) A_ul nbar(nu_J) = 3 A_ul nbar for common A/nbar",
        "mode": mode,
        "terms": terms,
        "note": "Radiative pumping/depopulation of lower 2^3S; not its M1 decay rate.",
    }


def critical_hanle_field_T(
    *,
    K: int,
    Q_abs: int,
    g_J: float,
    effective_relaxation_rate_s_inv: float,
) -> dict[str, Any]:
    """Critical Hanle field EQ-045 for one level/coherence diagnostic."""
    if K <= 0 or Q_abs <= 0 or Q_abs > K:
        raise ValidationError("critical Hanle field requires K>=1 and 1<=|Q|<=K")
    g = abs(float(g_J))
    gamma = float(effective_relaxation_rate_s_inv)
    if not math.isfinite(gamma) or gamma <= 0.0:
        raise ValidationError("effective_relaxation_rate_s_inv must be finite and > 0")
    if g == 0.0:
        return {
            "K": int(K),
            "Q_abs": int(Q_abs),
            "g_J": float(g_J),
            "Gamma_eff_s_inv": gamma,
            "B_H_T": None,
            "B_H_G": None,
            "applicable": False,
            "reason": "g_J=0: no linear Zeeman precession (J=0)",
        }
    omega_L_per_T = abs(BOHR_MAGNETON.value) / REDUCED_PLANCK_CONSTANT.value
    B_T = gamma / (Q_abs * g * omega_L_per_T)
    return {
        "K": int(K),
        "Q_abs": int(Q_abs),
        "g_J": float(g_J),
        "Gamma_eff_s_inv": gamma,
        "B_H_T": float(B_T),
        "B_H_G": float(tesla_to_gauss(B_T)),
        "applicable": True,
        "formula": "EQ-045: B_H = Gamma_eff / (|Q| |g_J| mu_B/hbar)",
    }


def effective_relaxation_diagnostics(
    radiation: RadiationField,
    atomic_system: HeIAtomicSystem | None = None,
    *,
    collisions: Any | None = None,
    settings: SEESolverSettings | None = None,
    include_metastable_m1: bool = True,
    catalog: Any | None = None,
) -> dict[str, Any]:
    """Assemble effective coherence relaxation rates and critical fields.

    Lower 2^3S:
      Gamma_eff(K) = R_rad,pump + A_M1 + Gamma_coll,alignment_destruction(K)
      (other channels are listed as missing, not silently assumed zero).
    Upper 2^3P_J:
      Gamma_eff(K) = A_ul + Gamma_coll,alignment_destruction(J,K)
      (other radiative pumping channels are absent from the two-term model).
    """
    system = atomic_system or HeIAtomicSystem.load_default()
    settings = settings or SEESolverSettings()
    lifetimes = level_lifetimes(system, include_metastable_m1=include_metastable_m1)
    pump = radiative_pumping_rate_lower_s_inv(radiation, system, settings=settings)
    cat = catalog
    if include_metastable_m1 and cat is None:
        try:
            cat = _default_collision_catalog()
        except Exception:
            cat = None
    if include_metastable_m1:
        if rec_info := lifetimes.get("lower", {}):
            A_m1 = rec_info.get("A_M1_s-1")
        else:
            A_m1 = None
    else:
        A_m1 = None
    A_m1_value = float(A_m1) if A_m1 is not None else None

    collision_rates: dict[str, dict[str, float]] = {}
    for term_key, J in [("lower", 1.0), ("upper", 0.0), ("upper", 1.0), ("upper", 2.0)]:
        max_k = int(round(2.0 * J))
        if max_k <= 0:
            continue
        key = f"{term_key}_J{J:g}"
        collision_rates[key] = {}
        for K in range(1, max_k + 1):
            rate = (
                float(collisions.alignment_destruction_rate_s_inv(term_key, J, K))
                if collisions is not None
                else 0.0
            )
            collision_rates[key][f"K={K}"] = rate

    critical_fields: list[dict[str, Any]] = []
    lower_g = system.lande_g("lower", 1.0)
    for K in (1, 2):
        gamma = (
            pump["rate_s_inv"]
            + (A_m1_value or 0.0)
            + collision_rates["lower_J1"][f"K={K}"]
        )
        for q_abs in range(1, K + 1):
            item = critical_hanle_field_T(
                K=K,
                Q_abs=q_abs,
                g_J=lower_g,
                effective_relaxation_rate_s_inv=gamma,
            )
            item.update(
                {
                    "term": "2^3S",
                    "term_key": "lower",
                    "J": 1.0,
                    "level_J": 1.0,
                    "Gamma_components_s_inv": {
                        "radiative_pumping": pump["rate_s_inv"],
                        "metastable_M1": A_m1_value,
                        "collision_alignment_destruction_K": collision_rates[
                            "lower_J1"
                        ][f"K={K}"],
                    },
                    "missing_or_omitted_channels": [
                        "photoionization",
                        "other radiative pumping (3888/7065/5876 etc.; not in M2-A)",
                        "unsupplied collision channels",
                    ],
                }
            )
            critical_fields.append(item)

    for J in (1.0, 2.0):
        g_u = system.lande_g("upper", J)
        tr = system.transitions[J]
        for K in range(1, int(round(2.0 * J)) + 1):
            gamma = float(tr.A_ul_s) + collision_rates[f"upper_J{J:g}"][f"K={K}"]
            for q_abs in range(1, K + 1):
                item = critical_hanle_field_T(
                    K=K,
                    Q_abs=q_abs,
                    g_J=g_u,
                    effective_relaxation_rate_s_inv=gamma,
                )
                item.update(
                    {
                        "term": "2^3P",
                        "term_key": "upper",
                        "J": float(J),
                        "level_J": float(J),
                        "Gamma_components_s_inv": {
                            "radiative_spontaneous_A_ul": float(tr.A_ul_s),
                            "collision_alignment_destruction_K": collision_rates[
                                f"upper_J{J:g}"
                            ][f"K={K}"],
                        },
                        "missing_or_omitted_channels": [
                            "other radiative pumping/cascade (not in M2-A)",
                            "unsupplied collision channels",
                        ],
                    }
                )
                critical_fields.append(item)
    critical_fields.append(
        {
            "term": "2^3P",
            "term_key": "upper",
            "J": 0.0,
            "K": 1,
            "Q_abs": 1,
            "g_J": 0.0,
            "Gamma_eff_s_inv": float(system.transitions[0.0].A_ul_s),
            "B_H_T": None,
            "B_H_G": None,
            "applicable": False,
            "reason": "J=0 has only M=0 and no orientation/alignment; g_J=0, no linear Hanle precession",
        }
    )

    return {
        "lifetimes": lifetimes,
        "radiative_pumping_lower": pump,
        "effective_relaxation_rates_s_inv": {
            "lower_2S3_J1": {
                "K=1": pump["rate_s_inv"]
                + (A_m1_value or 0.0)
                + collision_rates["lower_J1"]["K=1"],
                "K=2": pump["rate_s_inv"]
                + (A_m1_value or 0.0)
                + collision_rates["lower_J1"]["K=2"],
            },
            "upper_2P3": {
                f"J={J:g}": {
                    f"K={K}": float(system.transitions[J].A_ul_s)
                    + collision_rates[f"upper_J{J:g}"][f"K={K}"]
                    for K in range(1, int(round(2.0 * J)) + 1)
                }
                for J in (1.0, 2.0)
            },
        },
        "collision_alignment_destruction_rates_s_inv": collision_rates,
        "collision_model": "none" if collisions is None else "explicit_rates",
        "critical_hanle_fields": critical_fields,
        "assumptions": [
            "Critical fields use weak-field EQ-045 and explicit effective relaxation components; the full SEE Hamiltonian remains exact within the LS term.",
            "Lower-level effective rate follows EQ-046 including 10830 radiative pumping, acquired A_M1 when available and explicitly supplied collision alignment destruction.",
            "Upper-level effective rate uses spontaneous A_ul plus explicit collisional destruction if supplied; other term/line pumping is not in the two-term model.",
            "Missing channels are recorded, never inserted as arbitrary rates.",
        ],
    }


def classify_hanle_regime(
    field_T: float,
    critical_field_T: float | None,
    *,
    weak_ratio: float = 0.1,
    saturated_ratio: float = 10.0,
) -> dict[str, Any]:
    """Classify weak/intermediate/saturated Hanle sensitivity.

    The thresholds B/B_H < 0.1 and > 10 are explicit reporting conventions
    (corresponding to |H|>0.995 and |H|<0.0995 in the single-coherence
    EQ-043 model); they are not sharp physical boundaries.
    """
    B = abs(float(field_T))
    if (
        not math.isfinite(B)
        or not math.isfinite(float(weak_ratio))
        or not math.isfinite(float(saturated_ratio))
    ):
        raise ValidationError("field and regime thresholds must be finite")
    if weak_ratio <= 0.0 or saturated_ratio <= 1.0 or saturated_ratio <= weak_ratio:
        raise ValidationError(
            "regime thresholds must satisfy 0 < weak_ratio < 1 < saturated_ratio"
        )
    if critical_field_T is None:
        return {
            "regime": "not_applicable",
            "field_T": B,
            "critical_field_T": None,
            "ratio_B_over_BH": None,
            "analytic_EQ043_modulus": None,
            "thresholds": {
                "weak_ratio": weak_ratio,
                "saturated_ratio": saturated_ratio,
                "note": "explicit reporting convention, not a sharp physical boundary",
            },
        }
    BH = abs(float(critical_field_T))
    if BH == 0.0:
        raise ValidationError("critical_field_T must be non-zero")
    x = B / BH
    if B == 0.0:
        regime = "zero_field"
    elif x < weak_ratio:
        regime = "weak"
    elif x <= saturated_ratio:
        regime = "intermediate"
    else:
        regime = "saturated"
    return {
        "regime": regime,
        "field_T": B,
        "field_G": float(tesla_to_gauss(B)),
        "critical_field_T": BH,
        "critical_field_G": float(tesla_to_gauss(BH)),
        "ratio_B_over_BH": float(x),
        "analytic_EQ043_modulus": float(1.0 / math.sqrt(1.0 + x * x)),
        "analytic_EQ043_phase_rad": float(-math.atan(x)),
        "analytic_EQ044_linear_rotation_rad": float(-0.5 * math.atan(x)),
        "thresholds": {
            "weak_ratio": weak_ratio,
            "saturated_ratio": saturated_ratio,
            "note": "explicit reporting convention, not a sharp physical boundary",
        },
    }


def _find_critical_field(
    critical_fields: list[dict[str, Any]],
    *,
    term_key: str,
    J: float,
    K: int,
    Q_abs: int,
) -> dict[str, Any] | None:
    for item in critical_fields:
        if (
            item.get("term_key") == term_key
            and abs(float(item.get("J", -1.0)) - float(J)) < 1e-9
            and int(item.get("K", -1)) == int(K)
            and int(item.get("Q_abs", -1)) == int(Q_abs)
        ):
            return item
    return None


def _wrap_pi(angle: float) -> float:
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def _wrap_half_pi(angle: float) -> float:
    return float((angle + 0.5 * math.pi) % math.pi - 0.5 * math.pi)


def hanle_alignment_response(
    result: StatisticalEquilibriumResult,
    reference_result: StatisticalEquilibriumResult | None,
    *,
    field_T: float,
    atomic_system: HeIAtomicSystem | None = None,
    relaxation_diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Quantify Hanle depolarization/rotation from full SEE tensors.

    The rank norms are frame invariant.  The alignment-plane rotation is
    defined from the lower J=1 rank-2 Q=2 tensor phase:
    Delta_chi = 1/2 [arg rho^2_2(B) - arg rho^2_2(0)] (wrapped to [-pi/2,pi/2]),
    in the same quantization frame for B and zero-field reference.
    """
    system = atomic_system or HeIAtomicSystem.load_default()
    B = abs(float(field_T))
    lower_norm_B = float(result.alignment["lower_alignment_K2_norm"])
    lower_norm_0 = (
        float(reference_result.alignment["lower_alignment_K2_norm"])
        if reference_result is not None
        else (lower_norm_B if B == 0.0 else None)
    )
    upper_norm_B = float(result.alignment["upper_alignment_K2_K3_K4_norm"])
    upper_norm_0 = (
        float(reference_result.alignment["upper_alignment_K2_K3_K4_norm"])
        if reference_result is not None
        else (upper_norm_B if B == 0.0 else None)
    )

    def _ratio(v: float, v0: float | None) -> float | None:
        if v0 is None or v0 <= 1e-15:
            return None
        return float(v / v0)

    def _phase_rotation(term: str, J: float, K: int, Q: int) -> dict[str, Any]:
        if reference_result is None:
            return {"available": False, "reason": "no zero-field reference"}
        try:
            vB = result.tensor(term, J, J, K, Q)
            v0 = reference_result.tensor(term, J, J, K, Q)
        except KeyError:
            return {"available": False, "reason": "tensor component absent"}
        scale = max(abs(v0), 1e-15)
        if abs(vB) < 1e-13 or abs(v0) < 1e-13:
            return {
                "available": False,
                "reason": "Q component vanishes at B or at zero-field reference",
                "abs_B": abs(vB),
                "abs_zero": abs(v0),
            }
        if abs(vB) < 1.0e-4 * abs(v0):
            return {
                "available": False,
                "reason": (
                    "Q=+/-2 coherence amplitude is <1e-4 of its zero-field value; "
                    "its phase/rotation diagnostic is degenerate at saturation"
                ),
                "abs_B": abs(vB),
                "abs_zero": abs(v0),
                "relative_amplitude": float(abs(vB) / scale),
            }
        dphase = _wrap_pi(math.atan2((vB * np.conj(v0)).imag, (vB * np.conj(v0)).real))
        rotation = (
            _wrap_half_pi(0.5 * dphase) if K == 2 and abs(Q) == 2 else 0.5 * dphase
        )
        return {
            "available": True,
            "delta_tensor_phase_rad": float(dphase),
            "half_phase_linear_rotation_rad": float(rotation),
            "half_phase_linear_rotation_deg": float(math.degrees(rotation)),
            "abs_B": float(abs(vB)),
            "abs_zero": float(abs(v0)),
            "relative_amplitude": float(abs(vB) / scale),
        }

    response = {
        "field_T": B,
        "field_G": float(tesla_to_gauss(B)),
        "lower_alignment_K2_norm": lower_norm_B,
        "lower_alignment_K2_norm_zero_field": lower_norm_0,
        "lower_alignment_K2_depolarization_ratio": _ratio(lower_norm_B, lower_norm_0),
        "lower_orientation_K1_norm": float(
            result.alignment["lower_orientation_K1_norm"]
        ),
        "upper_alignment_K2_K3_K4_norm": upper_norm_B,
        "upper_alignment_K2_K3_K4_norm_zero_field": upper_norm_0,
        "upper_alignment_depolarization_ratio": _ratio(upper_norm_B, upper_norm_0),
        "lower_rho20": result.alignment["lower_rho20"],
        "lower_rho22": result.alignment["lower_rho22"],
        "lower_alignment_plane_rotation_Q2": _phase_rotation("lower", 1.0, 2, 2),
        "upper_J2_alignment_plane_rotation_Q2": _phase_rotation("upper", 2.0, 2, 2),
        "rotation_convention": (
            "Atomic alignment-plane diagnostic: 0.5*arg(rho^2_2) relative to "
            "the zero-field solution in the same quantization frame; not an "
            "emergent Stokes polarization angle."
        ),
    }
    if relaxation_diagnostics is not None:
        cfs = relaxation_diagnostics.get("critical_hanle_fields", [])
        lower_cf = _find_critical_field(cfs, term_key="lower", J=1.0, K=2, Q_abs=2)
        upper_cfs = {}
        for J in (1.0, 2.0):
            item = _find_critical_field(cfs, term_key="upper", J=J, K=2, Q_abs=2)
            if item is not None:
                upper_cfs[f"J={J:g}"] = item
        response["regimes"] = {
            "lower_K2_Q2": classify_hanle_regime(
                B, lower_cf.get("B_H_T") if lower_cf else None
            ),
            "upper_K2_Q2": {
                f"J={J:g}": classify_hanle_regime(
                    B, item.get("B_H_T") if item else None
                )
                for J, item in [
                    (1.0, upper_cfs.get("J=1")),
                    (2.0, upper_cfs.get("J=2")),
                ]
            },
        }
        # Exact single-coherence complex factor for Q=2 using the critical field.
        if lower_cf and lower_cf.get("B_H_T"):
            x = B / abs(lower_cf["B_H_T"])
            H = 1.0 / (1.0 + 1j * x)
            response["lower_analytic_EQ043_factor_at_Q2"] = {
                "real": float(H.real),
                "imag": float(H.imag),
                "modulus": float(abs(H)),
                "phase_rad": float(math.atan2(H.imag, H.real)),
                "linear_rotation_rad": float(-0.5 * math.atan(x)),
                "note": "single-coherence EQ-043/Q=2 diagnostic; full SEE is normative",
            }
        else:
            response["lower_analytic_EQ043_factor_at_Q2"] = None
    # Warnings/ambiguity notes based on regime.
    warnings: list[str] = []
    reg = response.get("regimes", {}).get("lower_K2_Q2", {})
    if reg.get("regime") == "saturated":
        warnings.append(
            "Field is in the lower-level saturated Hanle regime (B > 10 B_H^lower): "
            "linear-polarization magnitudes lose first-order sensitivity to |B|; "
            "saturated signals do not uniquely determine field strength."
        )
    if B > 0.0:
        warnings.append(
            "Pure K=2 linear alignment is invariant under B -> -B; linear "
            "polarization alone cannot determine the sign of the field vector "
            "and has a 90-degree Van Vleck-type orientation ambiguity unless "
            "additional information resolves it."
        )
    response["warnings"] = warnings
    return response


def o20_regime_boundaries(
    radiation: RadiationField | None = None,
    atomic_system: HeIAtomicSystem | None = None,
    *,
    nbar: float | None = None,
    doppler_width_km_s: float | None = None,
) -> dict[str, Any]:
    """Compute O20 EQ-047/EQ-048 boundaries from explicit inputs/model.

    No value is invented: B_I uses the explicitly supplied/derived nbar;
    B_II/B_III use NIST A_ul and fine-structure splitting; B_IV uses the
    supplied Doppler width convention.
    """
    system = atomic_system or HeIAtomicSystem.load_default()
    A = float(system.transitions[1.0].A_ul_s)
    omega_L_per_T = BOHR_MAGNETON.value / REDUCED_PLANCK_CONSTANT.value
    B_II_T = A / (2.0 * omega_L_per_T)
    e1 = system.transitions[1.0].frequency_Hz
    e2 = system.transitions[2.0].frequency_Hz
    delta_nu_21 = abs(float(e1 - e2))
    # ω_B = eB/m_e = 2 ω_L; set 2 ω_L / (2π) = Δν.
    B_III_T = delta_nu_21 / (2.0 * omega_L_per_T / (2.0 * math.pi))
    # equivalent: B_III = h Δν / (2 mu_B)
    B_III_T_check = PLANCK_CONSTANT.value * delta_nu_21 / (2.0 * BOHR_MAGNETON.value)
    if not math.isclose(B_III_T, B_III_T_check, rel_tol=1e-12):
        raise ValidationError("internal B_III conversion mismatch")
    nbar_value = nbar
    if nbar_value is None and radiation is not None:
        nu_ref = weighted_transition_frequency(system)
        nbar_value = float(radiation.tensors_at(nu_ref).nbar)
    B_I_G = 0.2e-3 * (float(nbar_value) / 1.0e-4) if nbar_value is not None else None
    B_IV_G = (
        3000.0 * (float(doppler_width_km_s) / 10.0)
        if doppler_width_km_s is not None
        else None
    )
    return {
        "B_I_G": B_I_G,
        "B_I_formula": "O20 order-of-magnitude: 0.2 mG * (nbar_1083 / 1e-4); not a sharp critical field",
        "nbar_used": float(nbar_value) if nbar_value is not None else None,
        "B_II_G": float(tesla_to_gauss(B_II_T)),
        "B_II_formula": "omega_B = eB/m_e = 2 omega_L > A_ul => B_II = A_ul/(2 mu_B/hbar)",
        "B_III_G": float(tesla_to_gauss(B_III_T)),
        "B_III_formula": "2 omega_L > 2 pi (nu_J1 - nu_J2) => upper J-mixing/Paschen-Back boundary",
        "upper_fine_structure_splitting_Hz": float(delta_nu_21),
        "B_IV_G": B_IV_G,
        "B_IV_formula": "O20 order-of-magnitude: 3 kG * (Delta_v / 10 km/s), Delta_v = O20 Gaussian width parameter",
        "doppler_width_used_km_s": float(doppler_width_km_s)
        if doppler_width_km_s is not None
        else None,
        "provenance": "Derived from NIST atomic model + CODATA 2022; formulas follow Oklopcic et al. (2020) Sec. 2/EQ-047/EQ-048.",
    }
