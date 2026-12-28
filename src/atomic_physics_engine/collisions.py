"""Collisional physics module for the He I 10830 engine (magnetic/collision stage).

The module separates:

* the **acquired collision/depolarization catalogue** read read-only from the
  SHA-256-verified ExoData table (published/order-of-magnitude values and
  explicit gaps are preserved verbatim, including units and provenance);
* **explicit collision processes** supplied to the density-matrix solver:
  inelastic level transfer (EQ-030), rank-dependent depolarization/alignment
  destruction (EQ-031), collisional tensor transfer (EQ-032) and an elastic
  broadening record interface (not applied to the zero-width atomic SEE);
* the **collision superoperator** added once to the radiation/SEE stage Liouville/SEE
  operator.  No rate is ever substituted by a hidden default.

Policy: with ``collision_model='none'`` no collision term acts.  To enable
collisions construct a :class:`CollisionModel` from explicit rates and pass it
to the SEE solver with ``collision_model='explicit_rates'``.  Because the
acquired He I collision data are incomplete (no upper-level rank-resolved
rates, no He(2^3S)+H spin-exchange rate, no photoionization/recombination
tables), a partial model is rejected unless the caller explicitly sets
``allow_partial=True`` and records a ``partial_scope_note``.  Order-of-magnitude
and sensitivity-assumed rates likewise require explicit opt-in flags and stay
labelled in every result manifest.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import csv
import io
import math
from typing import Any, Iterable, Mapping

import numpy as np

from .atomic_system import HeIAtomicSystem
from .constants import BOLTZMANN_CONSTANT
from .density_matrix import block_to_tensors, tensors_to_block
from .errors import MissingCollisionDataError, MissingDataError, ValidationError
from .provenance import ExoDataAccess
from .units import cm_to_joule

COLLISION_TABLE_RELATIVE_PATH = "data/derived/magnetic_foundation/collision_depolarization_parameters_2026-12-23.csv"
COLLISION_NOTES_RELATIVE_PATH = (
    "data/derived/magnetic_foundation/collision_depolarization_notes.md"
)

_ALLOWED_CATEGORIES = {
    "inelastic_excitation",
    "inelastic_deexcitation",
    "elastic",
    "depolarizing",
    "alignment_transfer",
    "external_loss",
    "level_transfer",
    "broadening",
    "photoionization",
    "recombination",
}
_ALLOWED_QUALITIES = {
    "published",
    "published_derived",
    "published_order_of_magnitude",
    "derived_order_of_magnitude",
    "user_supplied",
    "sensitivity_assumed",
    "derived_detailed_balance",
    "missing",
}
_ORDER_OF_MAGNITUDE_QUALITIES = {
    "published_order_of_magnitude",
    "derived_order_of_magnitude",
}
_ASSUMED_QUALITIES = {"sensitivity_assumed"}

# Affected-equation map for manifests/reports (scientific requirements equation registry).
_AFFECTED_EQUATIONS = {
    "inelastic_excitation": ["EQ-009", "EQ-030"],
    "inelastic_deexcitation": ["EQ-009", "EQ-030"],
    "elastic": ["EQ-009", "EQ-031", "EQ-042", "EQ-060", "EQ-061"],
    "depolarizing": ["EQ-009", "EQ-031", "EQ-042", "EQ-045", "EQ-046"],
    "alignment_transfer": ["EQ-009", "EQ-032"],
    "external_loss": ["EQ-009", "EQ-030", "EQ-033"],
    "level_transfer": ["EQ-009", "EQ-030"],
    "broadening": ["EQ-042", "EQ-053", "EQ-060", "EQ-061", "EQ-062"],
    "photoionization": ["EQ-009", "EQ-033", "EQ-046"],
    "recombination": ["EQ-009", "EQ-033"],
}


# ---------------------------------------------------------------------------
# Unit conversions and rate resolution
# ---------------------------------------------------------------------------


def _cm3_s_to_m3_s(value: float) -> float:
    return float(value) * 1.0e-6


def _cm2_to_m2(value: float) -> float:
    return float(value) * 1.0e-4


def _cm3_to_m3(value: float) -> float:
    return float(value) * 1.0e6


def _finite_positive(value: Any, name: str) -> float:
    v = float(value)
    if not math.isfinite(v) or v <= 0.0:
        raise ValidationError(f"{name} must be finite and > 0")
    return v


def resolve_rate_s_inv(
    *,
    rate_coefficient_m3_s: float | None = None,
    density_m3: float | None = None,
    rate_s_inv: float | None = None,
    label: str = "collision rate",
) -> float:
    """Resolve either a two-body coefficient x density or a first-order rate."""
    computed = None
    if rate_coefficient_m3_s is not None:
        q = _finite_positive(rate_coefficient_m3_s, f"{label} rate_coefficient_m3_s")
        if density_m3 is None:
            raise MissingCollisionDataError(
                f"{label}: a rate coefficient was supplied without perturber "
                "number density; supply density_m3 or a resolved rate_s_inv"
            )
        n = _finite_positive(density_m3, f"{label} density_m3")
        computed = q * n
    if rate_s_inv is not None:
        direct = _finite_positive(rate_s_inv, f"{label} rate_s_inv")
        if computed is not None and not math.isclose(
            computed, direct, rel_tol=1e-10, abs_tol=1e-30
        ):
            raise ValidationError(
                f"{label}: coefficient*density ({computed:.6e} s^-1) and "
                f"supplied rate_s_inv ({direct:.6e} s^-1) disagree"
            )
        return direct if direct is not None else computed  # type: ignore[return-value]
    if computed is None:
        raise MissingCollisionDataError(
            f"{label}: no numeric rate supplied; missing collision rates are "
            "never replaced by hidden zeros"
        )
    return float(computed)


def detailed_balance_reverse_rate_coefficient(
    q_ij_m3_s: float,
    *,
    energy_i_J: float,
    energy_j_J: float,
    g_i: float,
    g_j: float,
    temperature_K: float,
) -> float:
    """EQ-030 reverse rate coefficient q_{j->i} from forward q_{i->j}.

    g_i q_ij = g_j q_ji exp[-(E_j - E_i)/(k_B T)] =>
    q_ji = (g_i/g_j) q_ij exp[(E_j - E_i)/(k_B T)].
    """
    q = _finite_positive(q_ij_m3_s, "forward rate coefficient")
    T = _finite_positive(temperature_K, "temperature_K")
    gi = _finite_positive(g_i, "g_i")
    gj = _finite_positive(g_j, "g_j")
    delta = float(energy_j_J) - float(energy_i_J)
    exponent = delta / (BOLTZMANN_CONSTANT.value * T)
    # Guard overflow explicitly rather than returning inf silently.
    if exponent > 700.0:
        raise ValidationError(
            "detailed-balance exponential overflow; check energies/temperature"
        )
    return float((gi / gj) * q * math.exp(exponent))


# ---------------------------------------------------------------------------
# Acquired ExoData collision catalogue
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AcquiredCollisionRecord:
    process_id: str
    raw_process: str
    raw_value: float | None
    raw_unit: str
    value_si: float | None
    unit_si: str
    temperature_or_energy: str
    uncertainty: str
    raw_status: str
    source: str
    equation_or_context: str
    quality: str
    missing: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "process_id": self.process_id,
            "raw_process": self.raw_process,
            "raw_value": self.raw_value,
            "raw_unit": self.raw_unit,
            "value_si": self.value_si,
            "unit_si": self.unit_si,
            "temperature_or_energy": self.temperature_or_energy,
            "uncertainty": self.uncertainty,
            "raw_status": self.raw_status,
            "source": self.source,
            "equation_or_context": self.equation_or_context,
            "quality": self.quality,
            "missing": self.missing,
        }


@dataclass(frozen=True)
class AcquiredCollisionCatalog:
    records: tuple[AcquiredCollisionRecord, ...]
    provenance: dict[str, Any]
    notes_text: str | None = None

    def get(self, process_id: str) -> AcquiredCollisionRecord:
        for rec in self.records:
            if rec.process_id == process_id:
                return rec
        raise KeyError(f"no acquired collision record {process_id!r}")

    def missing_records(self) -> list[AcquiredCollisionRecord]:
        return [r for r in self.records if r.missing]

    def available_records(self) -> list[AcquiredCollisionRecord]:
        return [r for r in self.records if not r.missing]

    def to_dict(self) -> dict[str, Any]:
        return {
            "provenance": self.provenance,
            "records": [r.to_dict() for r in self.records],
            "missing_process_ids": [r.process_id for r in self.missing_records()],
            "policy": "Values copied from the verified ExoData derived table; "
            "order-of-magnitude/approximate descriptions retained and never "
            "promoted to exact rates.",
        }


def _classify_catalog_quality(
    raw_status: str,
    raw_value: float | None,
    uncertainty: str = "",
    temperature_or_energy: str = "",
) -> str:
    s = raw_status.lower()
    if raw_value is None:
        return "missing"
    if "not found" in s or "not acquired" in s or "not tabulated" in s:
        return "missing"
    context = " ".join((raw_status, uncertainty, temperature_or_energy)).lower()
    if (
        "order-of-magnitude" in context
        or "approximate" in context
        or "estimate" in context
        or "~" in context
    ):
        if "derived" in s or "derived" in uncertainty.lower():
            return "derived_order_of_magnitude"
        return "published_order_of_magnitude"
    if "derived" in s:
        return "published_derived"
    return "published"


def load_acquired_collision_catalog(
    exodata_root: str | Path | None = None,
) -> AcquiredCollisionCatalog:
    """Read the verified ExoData collision table read-only.

    Returns machine-readable records with original values, SI conversions and
    explicit missing status flags.  No value is imputed for empty rows.
    """
    access = ExoDataAccess(exodata_root, verify=True)
    text = access.read_text(COLLISION_TABLE_RELATIVE_PATH)
    prov_csv = access.verified_provenance(COLLISION_TABLE_RELATIVE_PATH)
    notes = access.read_text(COLLISION_NOTES_RELATIVE_PATH)
    prov_notes = access.verified_provenance(COLLISION_NOTES_RELATIVE_PATH)

    def _pid(raw: str) -> str:
        raw_l = raw.lower()
        if "q_13a" in raw_l:
            return "q13a_triplet_to_singlet"
        if "q_31a" in raw_l:
            return "q31a_singlet_to_triplet"
        if "q_31b" in raw_l:
            return "q31b_singlet_to_triplet"
        if "he(2^3s) -> he(1^1s) radiative magnetic-dipole" in raw_l:
            return "A31_M1_radiative_decay"
        if "spin-exchange depolarization of he(2^3s) (cross section)" in raw_l:
            return "sigma_e_spin_exchange_He2S3"
        if (
            "depolarization rate coefficient r=sigma" in raw_l
            or "depolarization of he(2^3s) (rate" in raw_l
        ):
            return "R_e_spin_exchange_He2S3"
        if "collisional excitation 2^3s->2^3p" in raw_l:
            return "q_e_collisional_excitation_2S3_to_2P3"
        if "he(2^3s) + h spin-exchange elastic" in raw_l:
            return "R_He2S3_H_spin_exchange"
        if "he(2^3s) + h ->" in raw_l:
            return "Q31_He2S3_H_associative_ionization"
        if "photoionization of he(2^3s)" in raw_l:
            return "sigma_photoionization_He2S3_table"
        if "recombination he+" in raw_l:
            return "alpha_radiative_recombination_table"
        if "threshold electron density" in raw_l:
            return "n_e_depolarization_threshold_estimate"
        raise ValidationError(
            f"unrecognised acquired collision table row: {raw[:80]!r}"
        )

    reader = csv.DictReader(io.StringIO(text))
    records: list[AcquiredCollisionRecord] = []
    for row in reader:
        raw_val_text = (row.get("value") or "").strip()
        raw_val = float(raw_val_text) if raw_val_text else None
        raw_unit = (row.get("unit") or "").strip()
        if raw_unit == "cm^3 s^-1":
            unit_si, val_si = (
                "m^3 s^-1",
                (_cm3_s_to_m3_s(raw_val) if raw_val is not None else None),
            )
        elif raw_unit == "cm^2":
            unit_si, val_si = (
                "m^2",
                (_cm2_to_m2(raw_val) if raw_val is not None else None),
            )
        elif raw_unit == "s^-1":
            unit_si, val_si = "s^-1", raw_val
        elif raw_unit == "cm^-3":
            unit_si, val_si = (
                "m^-3",
                (_cm3_to_m3(raw_val) if raw_val is not None else None),
            )
        else:
            unit_si, val_si = raw_unit, raw_val
        raw_status = (row.get("status") or "").strip()
        uncertainty_text = (row.get("uncertainty") or "").strip()
        temp_text = (row.get("temperature_or_energy") or "").strip()
        records.append(
            AcquiredCollisionRecord(
                process_id=_pid(row.get("process", "")),
                raw_process=(row.get("process") or "").strip(),
                raw_value=raw_val,
                raw_unit=raw_unit,
                value_si=val_si,
                unit_si=unit_si,
                temperature_or_energy=temp_text,
                uncertainty=uncertainty_text,
                raw_status=raw_status,
                source=(row.get("source") or "").strip(),
                equation_or_context=(row.get("equation_or_context") or "").strip(),
                quality=_classify_catalog_quality(
                    raw_status, raw_val, uncertainty_text, temp_text
                ),
                missing=raw_val is None,
            )
        )
    provenance = {
        "table": prov_csv.to_dict(),
        "notes": prov_notes.to_dict(),
        "notes_text": notes,
    }
    return AcquiredCollisionCatalog(
        records=tuple(records), provenance=provenance, notes_text=notes
    )


# ---------------------------------------------------------------------------
# Explicit collision process schemas
# ---------------------------------------------------------------------------


def _validate_quality(quality: str) -> str:
    if quality not in _ALLOWED_QUALITIES:
        raise ValidationError(
            f"unknown collision quality {quality!r}; allowed: {sorted(_ALLOWED_QUALITIES)}"
        )
    if quality == "missing":
        raise MissingCollisionDataError(
            "missing collision rates cannot be added as active processes"
        )
    return quality


@dataclass(frozen=True)
class CollisionRate:
    """Generic elastic/broadening/inelastic metadata record with explicit rate.

    For population transfer use :class:`LevelTransferRate`; for depolarization
    use :class:`DepolarizationRate`; for tensor transfer use
    :class:`AlignmentTransferRate`.  This generic record is used for elastic
    broadening records and catalogue pass-through information.
    """

    process_id: str
    category: str
    rate_s_inv: float
    quality: str = "user_supplied"
    source: str = "user supplied"
    uncertainty: str | None = None
    equation_or_context: str = ""
    assumptions: tuple[str, ...] = ()
    perturber: str | None = None
    density_m3: float | None = None
    temperature_K: float | None = None
    raw_rate_coefficient_m3_s: float | None = None
    raw_rate_coefficient_unit: str | None = None

    def __post_init__(self):
        if not self.process_id:
            raise ValidationError("collision process_id must be non-empty")
        if self.category not in _ALLOWED_CATEGORIES:
            raise ValidationError(f"unknown collision category {self.category!r}")
        _validate_quality(self.quality)
        object.__setattr__(
            self, "rate_s_inv", _finite_positive(self.rate_s_inv, "rate_s_inv")
        )
        if self.density_m3 is not None:
            object.__setattr__(
                self, "density_m3", _finite_positive(self.density_m3, "density_m3")
            )
        if self.temperature_K is not None:
            object.__setattr__(
                self,
                "temperature_K",
                _finite_positive(self.temperature_K, "temperature_K"),
            )
        if self.raw_rate_coefficient_m3_s is not None:
            object.__setattr__(
                self,
                "raw_rate_coefficient_m3_s",
                _finite_positive(
                    self.raw_rate_coefficient_m3_s, "raw_rate_coefficient_m3_s"
                ),
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "process_id": self.process_id,
            "type": "CollisionRate",
            "category": self.category,
            "rate_s_inv": self.rate_s_inv,
            "quality": self.quality,
            "source": self.source,
            "uncertainty": self.uncertainty,
            "equation_or_context": self.equation_or_context,
            "assumptions": list(self.assumptions),
            "perturber": self.perturber,
            "density_m3": self.density_m3,
            "temperature_K": self.temperature_K,
            "raw_rate_coefficient_m3_s": self.raw_rate_coefficient_m3_s,
            "raw_rate_coefficient_unit": self.raw_rate_coefficient_unit,
            "units": {"rate_s_inv": "s^-1", "density_m3": "m^-3"},
            "affected_equations": _AFFECTED_EQUATIONS.get(self.category, []),
        }


@dataclass(frozen=True)
class DepolarizationRate:
    """Rank-dependent collisional relaxation EQ-031.

    ``K`` is a positive integer rank or ``None`` to apply to all same-level
    K>0 diagonal-J tensors of the selected term/level.  Scalar rate applied to
    all K is an explicit ``rank_independent_approximation`` and must be
    acknowledged at model level.
    """

    process_id: str
    term_key: str
    rate_s_inv: float
    J: float | None = None
    K: int | None = None
    quality: str = "user_supplied"
    source: str = "user supplied"
    assumptions: tuple[str, ...] = ()
    rank_independent_approximation: bool = False
    perturber: str | None = None
    density_m3: float | None = None
    raw_rate_coefficient_m3_s: float | None = None
    raw_rate_coefficient_unit: str | None = None

    def __post_init__(self):
        if not self.process_id:
            raise ValidationError("depolarization process_id must be non-empty")
        if self.term_key not in {"lower", "upper"}:
            raise ValidationError("depolarization term_key must be 'lower' or 'upper'")
        if self.J is not None:
            object.__setattr__(self, "J", float(self.J))
        if self.K is not None:
            k = int(self.K)
            if k <= 0:
                raise ValidationError(
                    "depolarization rank K must be > 0 (K=0 unaffected)"
                )
            object.__setattr__(self, "K", k)
        _validate_quality(self.quality)
        object.__setattr__(
            self, "rate_s_inv", _finite_positive(self.rate_s_inv, "rate_s_inv")
        )
        if self.K is None and not self.rank_independent_approximation:
            raise ValidationError(
                "DepolarizationRate with K=None (all K>0) must be explicitly "
                "flagged rank_independent_approximation=True"
            )
        if self.density_m3 is not None:
            object.__setattr__(
                self, "density_m3", _finite_positive(self.density_m3, "density_m3")
            )

    @property
    def category(self) -> str:
        return "depolarizing"

    def to_dict(self) -> dict[str, Any]:
        return {
            "process_id": self.process_id,
            "type": "DepolarizationRate",
            "category": self.category,
            "term_key": self.term_key,
            "J": self.J,
            "K": self.K,
            "rate_s_inv": self.rate_s_inv,
            "quality": self.quality,
            "source": self.source,
            "assumptions": list(self.assumptions),
            "rank_independent_approximation": self.rank_independent_approximation,
            "perturber": self.perturber,
            "density_m3": self.density_m3,
            "raw_rate_coefficient_m3_s": self.raw_rate_coefficient_m3_s,
            "raw_rate_coefficient_unit": self.raw_rate_coefficient_unit,
            "units": {"rate_s_inv": "s^-1"},
            "affected_equations": _AFFECTED_EQUATIONS["depolarizing"],
        }


@dataclass(frozen=True)
class LevelTransferRate:
    """Inelastic collisional population transfer between two levels (EQ-030).

    Rates are first-order rates (s^-1) for the explicit perturber density.  A
    directional rate ``source -> target`` removes the source level density
    matrix (including its alignments) and adds isotropic target population.
    ``target_term_key=None`` denotes an external loss channel (e.g. transition
    to an unmodelled singlet level); that channel is flagged trace-changing.
    """

    process_id: str
    source_term_key: str
    source_J: float
    target_term_key: str | None
    target_J: float | None
    rate_s_inv: float
    category: str = "level_transfer"
    quality: str = "user_supplied"
    source: str = "user supplied"
    assumptions: tuple[str, ...] = ()
    perturber: str | None = None
    density_m3: float | None = None
    raw_rate_coefficient_m3_s: float | None = None
    raw_rate_coefficient_unit: str | None = None

    def __post_init__(self):
        if not self.process_id:
            raise ValidationError("level-transfer process_id must be non-empty")
        if self.source_term_key not in {"lower", "upper"}:
            raise ValidationError("source_term_key must be 'lower' or 'upper'")
        if self.target_term_key is not None and self.target_term_key not in {
            "lower",
            "upper",
        }:
            raise ValidationError("target_term_key must be 'lower', 'upper' or None")
        if self.category not in {
            "inelastic_excitation",
            "inelastic_deexcitation",
            "level_transfer",
            "external_loss",
        }:
            raise ValidationError(
                "LevelTransferRate category must be inelastic_excitation, "
                "inelastic_deexcitation, level_transfer or external_loss"
            )
        object.__setattr__(self, "source_J", float(self.source_J))
        if self.target_J is not None:
            object.__setattr__(self, "target_J", float(self.target_J))
        if (self.target_term_key is None) != (self.target_J is None):
            raise ValidationError(
                "target_term_key and target_J must both be provided or both None"
            )
        _validate_quality(self.quality)
        object.__setattr__(
            self, "rate_s_inv", _finite_positive(self.rate_s_inv, "rate_s_inv")
        )
        if self.density_m3 is not None:
            object.__setattr__(
                self, "density_m3", _finite_positive(self.density_m3, "density_m3")
            )

    @property
    def is_external(self) -> bool:
        return self.target_term_key is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "process_id": self.process_id,
            "type": "LevelTransferRate",
            "category": self.category,
            "source_term_key": self.source_term_key,
            "source_J": self.source_J,
            "target_term_key": self.target_term_key,
            "target_J": self.target_J,
            "rate_s_inv": self.rate_s_inv,
            "quality": self.quality,
            "source": self.source,
            "assumptions": list(self.assumptions),
            "perturber": self.perturber,
            "density_m3": self.density_m3,
            "raw_rate_coefficient_m3_s": self.raw_rate_coefficient_m3_s,
            "raw_rate_coefficient_unit": self.raw_rate_coefficient_unit,
            "trace_conserving": not self.is_external,
            "units": {"rate_s_inv": "s^-1"},
            "affected_equations": _AFFECTED_EQUATIONS.get(
                "external_loss" if self.is_external else "level_transfer", []
            ),
        }


@dataclass(frozen=True)
class AlignmentTransferRate:
    """Isotropic collisional tensor transfer EQ-032 (conserves K and Q).

    Transfers rank-K (K>0) components from a source J1,J2 density block to a
    target J1',J2' block at the same rate (loss from source, gain to target).
    No K->K' coupling is implemented because no such He I data are acquired.
    """

    process_id: str
    source_term_key: str
    source_J1: float
    source_J2: float
    target_term_key: str
    target_J1: float
    target_J2: float
    K: int
    rate_s_inv: float
    quality: str = "user_supplied"
    source: str = "user supplied"
    assumptions: tuple[str, ...] = ()
    perturber: str | None = None
    density_m3: float | None = None
    raw_rate_coefficient_m3_s: float | None = None
    raw_rate_coefficient_unit: str | None = None

    def __post_init__(self):
        if not self.process_id:
            raise ValidationError("alignment-transfer process_id must be non-empty")
        for key in ("source_term_key", "target_term_key"):
            if getattr(self, key) not in {"lower", "upper"}:
                raise ValidationError(f"{key} must be 'lower' or 'upper'")
        for key in ("source_J1", "source_J2", "target_J1", "target_J2"):
            object.__setattr__(self, key, float(getattr(self, key)))
        k = int(self.K)
        if k <= 0:
            raise ValidationError("alignment transfer requires K>0")
        object.__setattr__(self, "K", k)
        _validate_quality(self.quality)
        object.__setattr__(
            self, "rate_s_inv", _finite_positive(self.rate_s_inv, "rate_s_inv")
        )
        if self.density_m3 is not None:
            object.__setattr__(
                self, "density_m3", _finite_positive(self.density_m3, "density_m3")
            )

    @property
    def category(self) -> str:
        return "alignment_transfer"

    def to_dict(self) -> dict[str, Any]:
        return {
            "process_id": self.process_id,
            "type": "AlignmentTransferRate",
            "category": self.category,
            "source_term_key": self.source_term_key,
            "source_J1": self.source_J1,
            "source_J2": self.source_J2,
            "target_term_key": self.target_term_key,
            "target_J1": self.target_J1,
            "target_J2": self.target_J2,
            "K": self.K,
            "rate_s_inv": self.rate_s_inv,
            "quality": self.quality,
            "source": self.source,
            "assumptions": list(self.assumptions),
            "perturber": self.perturber,
            "density_m3": self.density_m3,
            "raw_rate_coefficient_m3_s": self.raw_rate_coefficient_m3_s,
            "raw_rate_coefficient_unit": self.raw_rate_coefficient_unit,
            "units": {"rate_s_inv": "s^-1"},
            "affected_equations": _AFFECTED_EQUATIONS["alignment_transfer"],
        }


# ---------------------------------------------------------------------------
# Collision model and superoperator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CollisionModel:
    """Explicit collection of collision processes applied to the M2-A SEE."""

    processes: tuple[Any, ...] = ()
    elastic_records: tuple[CollisionRate, ...] = ()
    model_id: str = "explicit_collision_model"
    allow_partial: bool = False
    allow_order_of_magnitude: bool = False
    allow_sensitivity_assumed: bool = False
    allow_rank_independent_approximation: bool = False
    partial_scope_note: str = ""
    temperature_K: float | None = None

    def __post_init__(self):
        allowed_types = (
            DepolarizationRate,
            LevelTransferRate,
            AlignmentTransferRate,
            CollisionRate,
        )
        procs = tuple(self.processes)
        for p in procs:
            if not isinstance(p, allowed_types):
                raise ValidationError(
                    f"unsupported collision process object {type(p).__name__}"
                )
        el = tuple(self.elastic_records)
        for p in el:
            if not isinstance(p, CollisionRate):
                raise ValidationError("elastic_records must contain CollisionRate")
            if p.category not in {"elastic", "broadening"}:
                raise ValidationError(
                    "elastic_records must have category 'elastic' or 'broadening'"
                )
        object.__setattr__(self, "processes", procs)
        object.__setattr__(self, "elastic_records", el)
        if self.allow_partial and not self.partial_scope_note.strip():
            raise ValidationError(
                "allow_partial=True requires a non-empty partial_scope_note "
                "documenting which processes are omitted"
            )
        if self.temperature_K is not None:
            object.__setattr__(
                self,
                "temperature_K",
                _finite_positive(self.temperature_K, "temperature_K"),
            )

    # ------------------------------------------------------------- validation
    def validate_for_solver(self, system: HeIAtomicSystem) -> None:
        active = list(self.processes) + list(self.elastic_records)
        if not active:
            raise MissingCollisionDataError(
                "CollisionModel contains no processes; use collision_model='none' "
                "for the collision-free baseline instead"
            )
        for p in active:
            if (
                p.quality in _ORDER_OF_MAGNITUDE_QUALITIES
                and not self.allow_order_of_magnitude
            ):
                raise MissingCollisionDataError(
                    f"process {p.process_id!r} has order-of-magnitude quality "
                    f"{p.quality!r}; set allow_order_of_magnitude=True to "
                    "acknowledge this approximation explicitly"
                )
            if p.quality in _ASSUMED_QUALITIES and not self.allow_sensitivity_assumed:
                raise MissingCollisionDataError(
                    f"process {p.process_id!r} is a sensitivity-assumed rate "
                    "(not experimentally established); set "
                    "allow_sensitivity_assumed=True to acknowledge this"
                )
            if isinstance(p, DepolarizationRate):
                if (
                    p.rank_independent_approximation
                    and not self.allow_rank_independent_approximation
                ):
                    raise MissingCollisionDataError(
                        f"depolarization process {p.process_id!r} is rank-independent; "
                        "set allow_rank_independent_approximation=True explicitly"
                    )
                self._validate_depolarization_process(p, system)
            elif isinstance(p, LevelTransferRate):
                self._validate_level_transfer_process(p, system)
            elif isinstance(p, AlignmentTransferRate):
                self._validate_alignment_transfer_process(p, system)
            elif isinstance(p, CollisionRate):
                if p.category not in {"elastic", "broadening"}:
                    raise ValidationError(
                        f"generic CollisionRate {p.process_id!r} category "
                        f"{p.category!r} is metadata only; use DepolarizationRate, "
                        "LevelTransferRate or AlignmentTransferRate for SEE-active processes"
                    )
        missing = self.missing_required_processes()
        if missing and not self.allow_partial:
            raise MissingCollisionDataError(
                "collision model is incomplete; missing required processes: "
                + ", ".join(missing)
                + ". Supply them or set allow_partial=True with an explicit "
                "partial_scope_note recording the scientific limitation."
            )

    def _validate_depolarization_process(
        self, p: DepolarizationRate, system: HeIAtomicSystem
    ) -> None:
        js = sorted({st.J for st in system.states_for(p.term_key)})
        if p.J is not None:
            if not any(abs(p.J - j) < 1e-9 for j in js):
                raise ValidationError(
                    f"depolarization {p.process_id}: term {p.term_key} has no J={p.J}"
                )
            target_js = [p.J]
        else:
            target_js = js
        for j in target_js:
            max_k = int(round(2.0 * j))  # same-level J diagonal allows K<=2J
            if p.K is not None and p.K > max_k:
                raise ValidationError(
                    f"depolarization {p.process_id}: K={p.K} not allowed for J={j}"
                )

    def _validate_level_transfer_process(
        self, p: LevelTransferRate, system: HeIAtomicSystem
    ) -> None:
        js_src = {st.J for st in system.states_for(p.source_term_key)}
        if not any(abs(p.source_J - j) < 1e-9 for j in js_src):
            raise ValidationError(
                f"transfer {p.process_id}: source {p.source_term_key} has no J={p.source_J}"
            )
        if p.target_term_key is not None:
            js_tgt = {st.J for st in system.states_for(p.target_term_key)}
            if not any(abs(float(p.target_J) - j) < 1e-9 for j in js_tgt):
                raise ValidationError(
                    f"transfer {p.process_id}: target {p.target_term_key} has no J={p.target_J}"
                )

    def _validate_alignment_transfer_process(
        self, p: AlignmentTransferRate, system: HeIAtomicSystem
    ) -> None:
        for term_key, j1, j2 in (
            (p.source_term_key, p.source_J1, p.source_J2),
            (p.target_term_key, p.target_J1, p.target_J2),
        ):
            js = {st.J for st in system.states_for(term_key)}
            for j in (j1, j2):
                if not any(abs(j - x) < 1e-9 for x in js):
                    raise ValidationError(
                        f"alignment transfer {p.process_id}: {term_key} has no J={j}"
                    )
            kmin = int(round(abs(j1 - j2)))
            kmax = int(round(j1 + j2))
            if not (kmin <= p.K <= kmax):
                raise ValidationError(
                    f"alignment transfer {p.process_id}: K={p.K} not allowed for "
                    f"J1={j1},J2={j2} (allowed {kmin}..{kmax})"
                )

    def missing_required_processes(self) -> list[str]:
        """Return baseline process requirements not covered by active records."""
        missing: list[str] = []
        depol = [p for p in self.processes if isinstance(p, DepolarizationRate)]
        transfer = [p for p in self.processes if isinstance(p, LevelTransferRate)]
        align = [p for p in self.processes if isinstance(p, AlignmentTransferRate)]

        def has_depol(term: str, k: int) -> bool:
            return any(
                p.term_key == term
                and (p.K == k or p.K is None)
                and not p.rank_independent_approximation
                for p in depol
            )

        for k in (1, 2):
            if not has_depol("lower", k):
                missing.append(f"rank_resolved_depolarization_lower_K{k}")
        for k in (1, 2):
            if not has_depol("upper", k):
                missing.append(f"rank_resolved_depolarization_upper_K{k}")
        if not transfer:
            missing.append("inelastic_excitation_deexcitation_lower_upper")
        if not align:
            missing.append("collisional_alignment_transfer_matrix")
        if not self.elastic_records:
            missing.append("elastic_neutral_pressure_broadening")
        # Specific named missing literature/data records from the acquired catalog.
        proc_ids = {getattr(p, "process_id", "") for p in self.processes}
        if not any("He2S3_H" in pid or "he_2s3_h" in pid.lower() for pid in proc_ids):
            missing.append("He2S3_H_spin_exchange_rate")
        if not any(
            p.category in {"photoionization", "external_loss"} for p in self.processes
        ):
            missing.append("photoionization_He2S3_2P3_table")
        if not any(p.category == "recombination" for p in self.processes):
            missing.append("radiative_recombination_table")
        return missing

    # ----------------------------------------------------------- diagnostics
    def _process_quality_flags(self) -> dict[str, Any]:
        allp = list(self.processes) + list(self.elastic_records)
        return {
            "order_of_magnitude_processes": [
                p.process_id for p in allp if p.quality in _ORDER_OF_MAGNITUDE_QUALITIES
            ],
            "sensitivity_assumed_processes": [
                p.process_id for p in allp if p.quality in _ASSUMED_QUALITIES
            ],
            "rank_independent_depolarization_processes": [
                p.process_id
                for p in allp
                if isinstance(p, DepolarizationRate)
                and p.rank_independent_approximation
            ],
            "all_process_qualities": {p.process_id: p.quality for p in allp},
        }

    @property
    def trace_conserving(self) -> bool:
        return not any(
            isinstance(p, LevelTransferRate) and p.is_external for p in self.processes
        )

    def describe(self, system: HeIAtomicSystem | None = None) -> dict[str, Any]:
        processes = [p.to_dict() for p in self.processes]
        elastic = [p.to_dict() for p in self.elastic_records]
        flags = self._process_quality_flags()
        missing = self.missing_required_processes()
        return {
            "collision_model": "explicit_rates",
            "model_id": self.model_id,
            "active_process_count": len(self.processes) + len(self.elastic_records),
            "processes": processes,
            "elastic_records": elastic,
            "elastic_broadening_applied_to_zero_width_see": False,
            "elastic_broadening_note": (
                "Elastic/broadening records are carried for diagnostics and "
                "future line-profile/RT stages; the zero-width atomic SEE does "
                "not consume pressure-broadening damping."
            ),
            "allow_partial": self.allow_partial,
            "partial_scope_note": self.partial_scope_note,
            "allow_order_of_magnitude": self.allow_order_of_magnitude,
            "allow_sensitivity_assumed": self.allow_sensitivity_assumed,
            "allow_rank_independent_approximation": (
                self.allow_rank_independent_approximation
            ),
            "missing_required_processes": missing,
            "quality_flags": flags,
            "trace_conserving_internal_transfer": self.trace_conserving,
            "temperature_K": self.temperature_K,
            "affected_equations": sorted(
                {
                    eq
                    for p in list(self.processes) + list(self.elastic_records)
                    for eq in _AFFECTED_EQUATIONS.get(
                        getattr(p, "category", "level_transfer"), []
                    )
                }
            ),
            "policy": (
                "No missing collision rate is replaced by an arbitrary constant. "
                "Each active rate carries explicit units, quality, source and "
                "assumptions; missing processes are listed, not silently zeroed."
            ),
            "scientific_limitation": (
                "Acquired He I collision data are sparse and mostly not "
                "rank-resolved; upper 2^3P tensor rates, He(2^3S)+H spin-exchange, "
                "photoionization and recombination tables are MISSING. Any "
                "collision-enabled result is conditional on the listed rates and "
                "is not a quantitative high-density atmosphere prediction."
            ),
        }

    # --------------------------------------------------------- alignment rates
    def alignment_destruction_rate_s_inv(
        self, term_key: str, J: float, K: int
    ) -> float:
        """Diagnostic diagonal K>0 loss rate for term,J from active processes.

        Includes rank-dependent depolarization, inelastic/transfer out-scattering
        from that same-J block and direct alignment-transfer loss.  It is a
        diagnostic for critical-field estimates; the full collision
        superoperator remains normative in the SEE.
        """
        if K <= 0:
            return 0.0
        J = float(J)
        rate = 0.0
        for p in self.processes:
            if isinstance(p, DepolarizationRate):
                if (
                    p.term_key == term_key
                    and (p.J is None or abs(p.J - J) < 1e-9)
                    and (p.K is None or p.K == K)
                ):
                    rate += p.rate_s_inv
            elif isinstance(p, LevelTransferRate):
                if p.source_term_key == term_key and abs(p.source_J - J) < 1e-9:
                    rate += p.rate_s_inv
            elif isinstance(p, AlignmentTransferRate):
                if (
                    p.source_term_key == term_key
                    and abs(p.source_J1 - J) < 1e-9
                    and abs(p.source_J2 - J) < 1e-9
                    and p.K == K
                ):
                    rate += p.rate_s_inv
        return float(rate)

    # ------------------------------------------------------------ superoperator
    def apply(
        self,
        rho_lower: np.ndarray,
        rho_upper: np.ndarray,
        system: HeIAtomicSystem,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (L_coll[r]lower, L_coll[r]upper) with units s^-1."""
        dl = np.zeros_like(rho_lower, dtype=complex)
        du = np.zeros_like(rho_upper, dtype=complex)

        def _out(term_key: str) -> np.ndarray:
            return dl if term_key == "lower" else du

        def _rho(term_key: str) -> np.ndarray:
            return rho_lower if term_key == "lower" else rho_upper

        for p in self.processes:
            if isinstance(p, DepolarizationRate):
                term = p.term_key
                rho_t = _rho(term)
                out_t = _out(term)
                js = sorted({st.J for st in system.states_for(term)})
                if p.J is not None:
                    js = [j for j in js if abs(j - p.J) < 1e-9]
                for J in js:
                    idx = system.indices_for_level(term, J)
                    Ms = [st.M for st in system.states_for(term, J)]
                    block = rho_t[np.ix_(idx, idx)]
                    tensors = block_to_tensors(block, J, J, Ms, Ms)
                    loss_t: dict[tuple[int, int], complex] = {}
                    for (K, Q), val in tensors.items():
                        if K == 0:
                            continue
                        if p.K is not None and K != p.K:
                            continue
                        loss_t[(K, Q)] = -p.rate_s_inv * val
                    loss_block = tensors_to_block(loss_t, J, J, Ms, Ms)
                    out_t[np.ix_(idx, idx)] += loss_block

            elif isinstance(p, AlignmentTransferRate):
                # Loss from source block: subtract transferred K,Q components.
                src_term = p.source_term_key
                src = _rho(src_term)
                idx1 = system.indices_for_level(src_term, p.source_J1)
                idx2 = system.indices_for_level(src_term, p.source_J2)
                M1 = [st.M for st in system.states_for(src_term, p.source_J1)]
                M2 = [st.M for st in system.states_for(src_term, p.source_J2)]
                block = src[np.ix_(idx1, idx2)]
                tsrc = block_to_tensors(block, p.source_J1, p.source_J2, M1, M2)
                kvals = {(K, Q): val for (K, Q), val in tsrc.items() if K == p.K}
                if kvals:
                    loss_block = tensors_to_block(
                        {key: -p.rate_s_inv * val for key, val in kvals.items()},
                        p.source_J1,
                        p.source_J2,
                        M1,
                        M2,
                    )
                    _out(src_term)[np.ix_(idx1, idx2)] += loss_block
                # Gain to target block: add same K,Q components transferred.
                tgt_term = p.target_term_key
                tidx1 = system.indices_for_level(tgt_term, p.target_J1)
                tidx2 = system.indices_for_level(tgt_term, p.target_J2)
                TM1 = [st.M for st in system.states_for(tgt_term, p.target_J1)]
                TM2 = [st.M for st in system.states_for(tgt_term, p.target_J2)]
                if kvals:
                    gain_block = tensors_to_block(
                        {key: p.rate_s_inv * val for key, val in kvals.items()},
                        p.target_J1,
                        p.target_J2,
                        TM1,
                        TM2,
                    )
                    _out(tgt_term)[np.ix_(tidx1, tidx2)] += gain_block

            elif isinstance(p, LevelTransferRate):
                src_term = p.source_term_key
                src = _rho(src_term)
                sidx = system.indices_for_level(src_term, p.source_J)
                sblock = src[np.ix_(sidx, sidx)]
                trace_src = complex(np.trace(sblock))
                if abs(trace_src.imag) > 1e-10 * max(1.0, abs(trace_src)):
                    raise ValidationError(
                        f"non-real source trace in level transfer {p.process_id}"
                    )
                population = float(trace_src.real)
                # Removal acts on all elements (K=0 and K>0); incoming is isotropic.
                _out(src_term)[np.ix_(sidx, sidx)] += -p.rate_s_inv * sblock
                if not p.is_external:
                    tgt_term = p.target_term_key
                    tidx = system.indices_for_level(tgt_term, float(p.target_J))
                    g_t = len(tidx)
                    gain = np.eye(g_t, dtype=complex) * (
                        p.rate_s_inv * population / g_t
                    )
                    _out(tgt_term)[np.ix_(tidx, tidx)] += gain

            elif isinstance(p, CollisionRate):
                # Generic records not tied to a resolvable system state; only
                # explicit elastic/broadening records are allowed here and they
                # do not enter the zero-width SEE.
                if p.category not in {"elastic", "broadening"}:
                    raise ValidationError(
                        f"CollisionRate {p.process_id!r} category {p.category!r} "
                        "cannot be applied to the density matrix; use the typed "
                        "process classes"
                    )
        dl = 0.5 * (dl + dl.conj().T)
        du = 0.5 * (du + du.conj().T)
        return dl, du


# ---------------------------------------------------------------------------
# Helpers for building models from acquired data / explicit rates
# ---------------------------------------------------------------------------


def build_electron_spin_exchange_depolarization_model(
    electron_density_cm3: float,
    *,
    catalog: AcquiredCollisionCatalog | None = None,
    ranks: Iterable[int] = (1, 2),
    allow_partial: bool = True,
    partial_scope_note: str | None = None,
) -> CollisionModel:
    """Explicit lower-level depolarization model from O20's published estimate.

    Uses the acquired ``R_e_spin_exchange_He2S3`` value (7e-7 cm^3 s^-1,
    order-of-magnitude estimate) times an explicit electron density.  It is a
    scalar/rank-independent approximation applied to all requested K>0 lower
    tensors because no rank-resolved rates are acquired; both the order-of-
    magnitude and rank-independent flags must pass through this explicit
    helper and are recorded in the result manifest.
    """
    n_e = _finite_positive(electron_density_cm3, "electron_density_cm3")
    cat = catalog or load_acquired_collision_catalog()
    rec = cat.get("R_e_spin_exchange_He2S3")
    if rec.missing or rec.value_si is None:
        raise MissingCollisionDataError("acquired electron spin-exchange rate missing")
    n_e_m3 = n_e * 1.0e6
    # Confirm the equivalence of cm^-3*cm^3 s^-1 and SI.
    rate = rec.value_si * n_e_m3
    if not math.isclose(rate, rec.raw_value * n_e, rel_tol=1e-12):  # type: ignore[operator]
        raise ValidationError("electron spin-exchange unit conversion mismatch")
    processes = []
    for k in ranks:
        k_int = int(k)
        if k_int <= 0:
            raise ValidationError("depolarization ranks must be > 0")
        processes.append(
            DepolarizationRate(
                process_id=f"e_spin_exchange_lower_K{k_int}_rank_independent_approx",
                term_key="lower",
                J=1.0,
                K=k_int,
                rate_s_inv=rate,
                quality="derived_order_of_magnitude",
                source=(
                    "Oklopcic et al. (2020) ApJ 890, 88 Appendix; "
                    "ExoData derived table collision_depolarization_parameters_2026-12-23.csv "
                    "(R_e_spin_exchange_He2S3 = 7e-7 cm^3 s^-1, estimate)"
                ),
                assumptions=(
                    "Order-of-magnitude published estimate, not experimentally established.",
                    "Rank-independent scalar approximation applied to lower 2^3S K>0 coherences; not rank-resolved.",
                    f"Electron density explicitly supplied as {n_e:g} cm^-3; rate={rate:.6e} s^-1.",
                    "Elastic spin-exchange treated as pure K>0 coherence relaxation; no collisional alignment creation or upper-level transfer.",
                ),
                rank_independent_approximation=True,
                perturber="electron",
                density_m3=n_e_m3,
                raw_rate_coefficient_m3_s=rec.value_si,
                raw_rate_coefficient_unit="m^3 s^-1 (converted from cm^3 s^-1)",
            )
        )
    note = partial_scope_note or (
        "Only explicit electron spin-exchange lower-level rank-independent "
        "depolarization is active; all other collision channels are omitted; "
        "order-of-magnitude rate is for sensitivity/illustration only."
    )
    return CollisionModel(
        processes=tuple(processes),
        model_id="o20_electron_spin_exchange_lower_approx",
        allow_partial=allow_partial,
        allow_order_of_magnitude=True,
        allow_sensitivity_assumed=False,
        allow_rank_independent_approximation=True,
        partial_scope_note=note,
        temperature_K=None,
    )


def build_depolarization_model(
    rank_rates_s_inv: Mapping[tuple[str, float, int], float],
    *,
    quality: str = "sensitivity_assumed",
    source: str = "explicit user-supplied sensitivity rate (not experimentally established)",
    allow_partial: bool = True,
    allow_order_of_magnitude: bool = False,
    allow_sensitivity_assumed: bool = True,
    rank_independent_approximation: bool = False,
    partial_scope_note: str | None = None,
    assumptions: tuple[str, ...] = (),
) -> CollisionModel:
    """Build an explicit rank-resolved depolarization model from rates (s^-1)."""
    processes = []
    for i, ((term_key, J, K), rate) in enumerate(rank_rates_s_inv.items()):
        processes.append(
            DepolarizationRate(
                process_id=f"depol_{term_key}_J{J:g}_K{int(K)}_{i}",
                term_key=term_key,
                J=float(J),
                K=int(K),
                rate_s_inv=float(rate),
                quality=quality,
                source=source,
                assumptions=tuple(assumptions),
                rank_independent_approximation=rank_independent_approximation,
            )
        )
    if not processes:
        raise MissingCollisionDataError(
            "rank_rates_s_inv is empty; refusal to create a silent-zero collision model"
        )
    note = partial_scope_note or (
        "Only explicitly listed depolarization rates are active; all other "
        "collision channels are omitted. Rates labelled sensitivity_assumed "
        "are controlled test inputs, not measured/established rates."
    )
    return CollisionModel(
        processes=tuple(processes),
        model_id="explicit_rank_depolarization",
        allow_partial=allow_partial,
        allow_order_of_magnitude=allow_order_of_magnitude,
        allow_sensitivity_assumed=allow_sensitivity_assumed,
        allow_rank_independent_approximation=rank_independent_approximation,
        partial_scope_note=note,
    )


def level_energy_joule(system: HeIAtomicSystem, term_key: str, J: float) -> float:
    energies = system._level_energies(term_key)  # internal but read-only
    for jval, e_cm in energies.items():
        if abs(float(jval) - float(J)) < 1e-9:
            return float(cm_to_joule(e_cm))
    raise ValidationError(f"no level {term_key} J={J} in atomic system")


def build_level_transfer_pair(
    *,
    process_prefix: str,
    lower_J: float,
    upper_J: float,
    forward_rate_coefficient_m3_s: float | None = None,
    forward_rate_s_inv: float | None = None,
    density_m3: float | None = None,
    direction: str = "lower_to_upper",
    system: HeIAtomicSystem | None = None,
    temperature_K: float | None = None,
    detailed_balance_reverse: bool = False,
    quality: str = "sensitivity_assumed",
    source: str = "explicit user-supplied level-transfer sensitivity rate",
    assumptions: tuple[str, ...] = (),
    allow_partial: bool = True,
    allow_order_of_magnitude: bool = False,
    allow_sensitivity_assumed: bool = True,
    partial_scope_note: str | None = None,
) -> CollisionModel:
    """Construct explicit lower<->upper level population transfer records.

    If ``detailed_balance_reverse`` is True, ``system`` and ``temperature_K``
    are required and the reverse rate is derived from EQ-030; otherwise only
    the explicitly supplied directional rate is included (the opposite
    direction remains MISSING and is not silently set to an arbitrary rate).
    """
    sys = system or HeIAtomicSystem.load_default()
    q_eff = resolve_rate_s_inv(
        rate_coefficient_m3_s=forward_rate_coefficient_m3_s,
        density_m3=density_m3,
        rate_s_inv=forward_rate_s_inv,
        label=f"{process_prefix} forward",
    )
    if direction not in {"lower_to_upper", "upper_to_lower"}:
        raise ValidationError("direction must be lower_to_upper or upper_to_lower")
    src_term = "lower" if direction == "lower_to_upper" else "upper"
    tgt_term = "upper" if direction == "lower_to_upper" else "lower"
    src_J = float(lower_J if src_term == "lower" else upper_J)
    tgt_J = float(upper_J if tgt_term == "upper" else lower_J)
    cat_main = (
        "inelastic_excitation" if src_term == "lower" else "inelastic_deexcitation"
    )
    processes: list[Any] = [
        LevelTransferRate(
            process_id=f"{process_prefix}_{src_term}_to_{tgt_term}",
            source_term_key=src_term,
            source_J=src_J,
            target_term_key=tgt_term,
            target_J=tgt_J,
            rate_s_inv=q_eff,
            category=cat_main,
            quality=quality,
            source=source,
            assumptions=tuple(assumptions),
            density_m3=density_m3,
            raw_rate_coefficient_m3_s=forward_rate_coefficient_m3_s,
            raw_rate_coefficient_unit=(
                "m^3 s^-1" if forward_rate_coefficient_m3_s is not None else None
            ),
        )
    ]
    if detailed_balance_reverse:
        if temperature_K is None:
            raise MissingCollisionDataError(
                "detailed-balance reverse rate requires an explicit temperature_K"
            )
        if forward_rate_coefficient_m3_s is None:
            # Need coefficient to apply detailed-balance relation; use q_eff/density.
            if density_m3 is None:
                raise MissingCollisionDataError(
                    "detailed-balance reverse rate requires coefficient*density or density_m3"
                )
            q_coeff = q_eff / density_m3
        else:
            q_coeff = forward_rate_coefficient_m3_s
        # Convert to per-particle coefficient and derive reverse via EQ-030.
        if src_term == "lower":
            E_i = level_energy_joule(sys, "lower", src_J)
            E_j = level_energy_joule(sys, "upper", tgt_J)
            g_i = 2.0 * src_J + 1.0
            g_j = 2.0 * tgt_J + 1.0
        else:
            E_i = level_energy_joule(sys, "upper", src_J)
            E_j = level_energy_joule(sys, "lower", tgt_J)
            g_i = 2.0 * src_J + 1.0
            g_j = 2.0 * tgt_J + 1.0
        q_rev_coeff = detailed_balance_reverse_rate_coefficient(
            q_coeff,
            energy_i_J=E_i,
            energy_j_J=E_j,
            g_i=g_i,
            g_j=g_j,
            temperature_K=temperature_K,
        )
        if density_m3 is None:
            raise MissingCollisionDataError(
                "detailed-balance reverse effective rate requires density_m3"
            )
        rev_rate = q_rev_coeff * density_m3
        rev_cat = (
            "inelastic_deexcitation" if src_term == "lower" else "inelastic_excitation"
        )
        processes.append(
            LevelTransferRate(
                process_id=f"{process_prefix}_{tgt_term}_to_{src_term}_detailed_balance",
                source_term_key=tgt_term,
                source_J=tgt_J,
                target_term_key=src_term,
                target_J=src_J,
                rate_s_inv=rev_rate,
                category=rev_cat,
                quality="derived_detailed_balance",
                source=source + "; reverse via EQ-030 detailed balance",
                assumptions=tuple(assumptions)
                + (
                    f"Reverse rate derived from EQ-030 at T={temperature_K:g} K using level degeneracies 2J+1.",
                ),
                density_m3=density_m3,
                raw_rate_coefficient_m3_s=q_rev_coeff,
                raw_rate_coefficient_unit="m^3 s^-1 (reverse derived)",
            )
        )
    note = partial_scope_note or (
        "Only the explicitly supplied level-transfer pair is active; "
        "depolarization, elastic broadening, ionization/recombination and "
        "alignment transfer are omitted or remain MISSING."
    )
    return CollisionModel(
        processes=tuple(processes),
        model_id=f"{process_prefix}_model",
        allow_partial=allow_partial,
        allow_order_of_magnitude=allow_order_of_magnitude,
        allow_sensitivity_assumed=allow_sensitivity_assumed,
        allow_rank_independent_approximation=False,
        partial_scope_note=note,
        temperature_K=temperature_K,
    )


def acquired_metastable_m1_rate_s_inv(
    catalog: AcquiredCollisionCatalog | None = None,
) -> tuple[float, dict[str, Any]]:
    """Return acquired He(2^3S) M1 decay rate A31 and provenance metadata."""
    cat = catalog or load_acquired_collision_catalog()
    rec = cat.get("A31_M1_radiative_decay")
    if rec.missing or rec.value_si is None:
        raise MissingCollisionDataError("acquired A31 M1 radiative decay rate missing")
    return float(rec.value_si), {
        "process_id": rec.process_id,
        "raw_value": rec.raw_value,
        "raw_unit": rec.raw_unit,
        "value_si": rec.value_si,
        "unit_si": rec.unit_si,
        "source": rec.source,
        "equation_or_context": rec.equation_or_context,
        "raw_status": rec.raw_status,
        "quality": rec.quality,
        "provenance": cat.provenance["table"],
        "note": (
            "Metastable M1 radiative decay rate quoted by Oklopcic & Hirata "
            "(2018) from Drake (1971); not a collision rate."
        ),
    }


def collision_catalog_summary(
    catalog: AcquiredCollisionCatalog | None = None,
) -> dict[str, Any]:
    cat = catalog or load_acquired_collision_catalog()
    return {
        "provenance_file": cat.provenance["table"],
        "notes_file": cat.provenance["notes"],
        "records": [r.to_dict() for r in cat.records],
        "available_record_ids": [r.process_id for r in cat.available_records()],
        "missing_record_ids": [r.process_id for r in cat.missing_records()],
    }
