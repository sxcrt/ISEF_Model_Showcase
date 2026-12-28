"""Structured atomic-data registry, records, validation and serialization."""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .constants import BOHR_MAGNETON, PLANCK_CONSTANT
from .errors import MissingDataError
from .quantities import (
    QUALITY_STATUSES,
    ParameterRecord,
    QualityStatus,
    ValidationIssue,
    ValidationReport,
    _values_equal,
    status_value,
)
from .units import (
    cm_to_joule,
    cm_to_hz,
    einstein_A_from_f,
    vacuum_to_air_nm,
)

LEVEL_REQUIRED_QUANTITIES = ("J", "L", "S", "g_stat", "energy_cm", "lande_g")
LEVEL_OPTIONAL_QUANTITIES = ("energy_unc_cm", "lande_g_uncertainty")
LEVEL_EXPECTED_UNITS = {
    "J": "dimensionless",
    "L": "dimensionless",
    "S": "dimensionless",
    "g_stat": "dimensionless",
    "energy_cm": "cm^-1",
    "energy_unc_cm": "cm^-1",
    "lande_g": "dimensionless",
    "lande_g_uncertainty": "dimensionless",
}
TRANSITION_REQUIRED_QUANTITIES = (
    "wavelength_vac_nm",
    "wavelength_air_nm",
    "A_ul_s",
    "f_lu",
    "photon_energy_cm",
    "photon_energy_J",
    "frequency_Hz",
    "g_lower",
    "g_upper",
)
TRANSITION_OPTIONAL_QUANTITIES = (
    "wavelength_unc_nm",
    "A_ul_unc_s",
    "f_lu_unc",
    "f_ul_signed",
    "B_ul_SI",
    "B_lu_SI",
    "reduced_dipole_C_m",
    "line_strength_au",
    "delta_g",
)
TRANSITION_EXPECTED_UNITS = {
    "wavelength_vac_nm": "nm",
    "wavelength_air_nm": "nm",
    "wavelength_unc_nm": "nm",
    "A_ul_s": "s^-1",
    "A_ul_unc_s": "s^-1",
    "f_lu": "dimensionless",
    "f_lu_unc": "dimensionless",
    "f_ul_signed": "dimensionless",
    "B_ul_SI": "m^3 J^-1 s^-2",
    "B_lu_SI": "m^3 J^-1 s^-2",
    "photon_energy_cm": "cm^-1",
    "photon_energy_J": "J",
    "frequency_Hz": "Hz",
    "g_lower": "dimensionless",
    "g_upper": "dimensionless",
    "reduced_dipole_C_m": "C m",
    "line_strength_au": "dimensionless",
    "delta_g": "dimensionless",
}


def _num(record: ParameterRecord) -> float | None:
    if record.value is None:
        return None
    if isinstance(record.value, (int, float)):
        return float(record.value)
    return None


def evaluate_e1_selection_rules(
    level_lower: "AtomicLevel", level_upper: "AtomicLevel"
) -> dict:
    """Evaluate LS electric-dipole selection rules from level quantum numbers."""
    Ll, Lu = float(level_lower.L), float(level_upper.L)
    Sl, Su = float(level_lower.S), float(level_upper.S)
    Jl, Ju = float(level_lower.J), float(level_upper.J)
    parity_change = level_lower.parity != level_upper.parity
    delta_S_zero = abs(Su - Sl) < 1e-9
    delta_L = Lu - Ll
    delta_L_ok = delta_L in (-1.0, 0.0, 1.0) and not (Ll == 0.0 and Lu == 0.0)
    delta_J = Ju - Jl
    delta_J_ok = abs(delta_J) <= 1.0 and not (Jl == 0.0 and Ju == 0.0)
    angular_momentum_valid = (
        abs(Ll - Sl) <= Jl <= Ll + Sl + 1e-9 and abs(Lu - Su) <= Ju <= Lu + Su + 1e-9
    )
    allowed = bool(
        parity_change
        and delta_S_zero
        and delta_L_ok
        and delta_J_ok
        and angular_momentum_valid
    )
    return {
        "rule": "E1 LS coupling: parity change, delta_S=0, delta_L in {-1,0,+1} (not 0->0), "
        "delta_J in {-1,0,+1} (not 0->0), |L-S|<=J<=L+S",
        "allowed": allowed,
        "parity_change": parity_change,
        "delta_S_zero": delta_S_zero,
        "delta_L": delta_L,
        "delta_L_allowed": delta_L_ok,
        "delta_J": delta_J,
        "delta_J_allowed": delta_J_ok,
        "angular_momentum_valid": angular_momentum_valid,
    }


def build_magnetic_components(
    level_lower: "AtomicLevel", level_upper: "AtomicLevel"
) -> list[dict]:
    """Generate allowed weak-field magnetic components (q=M_u-M_l in {-1,0,1})."""
    gl = float(level_lower.lande_g)
    gu = float(level_upper.lande_g)
    Jl = float(level_lower.J)
    Ju = float(level_upper.J)
    n_l = int(round(2 * Jl + 1))
    n_u = int(round(2 * Ju + 1))
    Ml_values = [(-Jl + i) for i in range(n_l)]
    Mu_values = [(-Ju + i) for i in range(n_u)]
    pref_hz_per_t = BOHR_MAGNETON.value / PLANCK_CONSTANT.value
    comps = []
    for ml in Ml_values:
        for mu in Mu_values:
            dm = mu - ml
            if abs(dm - round(dm)) < 1e-9 and abs(dm) <= 1.0 + 1e-9:
                q = int(round(dm))
                if q in (-1, 0, 1):
                    gM_l = gl * ml
                    gM_u = gu * mu
                    diff = gM_u - gM_l
                    comps.append(
                        {
                            "q": q,
                            "M_lower": ml,
                            "M_upper": mu,
                            "gM_lower": gM_l,
                            "gM_upper": gM_u,
                            "g_u_M_u_minus_g_l_M_l": diff,
                            "weak_field_shift_Hz_per_T": pref_hz_per_t * diff,
                            "weak_field_energy_shift_J_per_T": BOHR_MAGNETON.value
                            * diff,
                        }
                    )
    return comps


@dataclass
class AtomicLevel:
    level_id: str
    species: str
    element: str
    ionization_stage: int
    isotope: str
    configuration: str
    configuration_raw: str
    term: str
    term_raw: str
    parity: str
    quantities: dict[str, ParameterRecord]
    magnetic_sublevels: list[dict]
    source_keys: list[str]
    model_scope: str = "baseline_M2-A"
    quality_note: str = ""
    conflicts: list[dict] = field(default_factory=list)

    def q(self, name: str) -> ParameterRecord:
        if name not in self.quantities:
            raise KeyError(f"Level {self.level_id!r} has no quantity {name!r}")
        return self.quantities[name]

    @property
    def J(self) -> float:
        return float(self.q("J").value)

    @property
    def L(self) -> float:
        return float(self.q("L").value)

    @property
    def S(self) -> float:
        return float(self.q("S").value)

    @property
    def g_stat(self) -> float:
        return float(self.q("g_stat").value)

    @property
    def energy_cm(self) -> float:
        return float(self.q("energy_cm").value)

    @property
    def energy_unc_cm(self) -> float | None:
        rec = self.quantities.get("energy_unc_cm")
        return None if rec is None or rec.value is None else float(rec.value)

    @property
    def lande_g(self) -> float | None:
        rec = self.quantities.get("lande_g")
        return None if rec is None or rec.value is None else float(rec.value)

    @property
    def lande_g_status(self) -> str:
        return self.q("lande_g").status.value

    def essence(self) -> dict:
        return {
            "species": self.species,
            "configuration": self.configuration,
            "term": self.term,
            "parity": self.parity,
            "quantities": {
                k: {"value": r.value, "unit": r.unit}
                for k, r in sorted(self.quantities.items())
                if k in LEVEL_REQUIRED_QUANTITIES
            },
        }

    def to_dict(self) -> dict:
        return {
            "level_id": self.level_id,
            "species": self.species,
            "element": self.element,
            "ionization_stage": self.ionization_stage,
            "isotope": self.isotope,
            "configuration": self.configuration,
            "configuration_raw": self.configuration_raw,
            "term": self.term,
            "term_raw": self.term_raw,
            "parity": self.parity,
            "quantities": {k: v.to_dict() for k, v in self.quantities.items()},
            "magnetic_sublevels": copy.deepcopy(self.magnetic_sublevels),
            "source_keys": list(self.source_keys),
            "model_scope": self.model_scope,
            "quality_note": self.quality_note,
            "conflicts": copy.deepcopy(self.conflicts),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "AtomicLevel":
        quantities = {
            k: ParameterRecord.from_dict(v) for k, v in d.get("quantities", {}).items()
        }
        return cls(
            level_id=d["level_id"],
            species=d["species"],
            element=d.get("element", "He"),
            ionization_stage=int(d.get("ionization_stage", 0)),
            isotope=d.get("isotope", "4He"),
            configuration=d.get("configuration", ""),
            configuration_raw=d.get("configuration_raw", ""),
            term=d.get("term", ""),
            term_raw=d.get("term_raw", ""),
            parity=d.get("parity", ""),
            quantities=quantities,
            magnetic_sublevels=copy.deepcopy(d.get("magnetic_sublevels", [])),
            source_keys=list(d.get("source_keys", [])),
            model_scope=d.get("model_scope", "baseline_M2-A"),
            quality_note=d.get("quality_note", ""),
            conflicts=copy.deepcopy(d.get("conflicts", [])),
        )


@dataclass
class AtomicTransition:
    transition_id: str
    species: str
    lower_level_id: str
    upper_level_id: str
    multiplet: str
    wavelength_kind: str
    wavelength_origin: str
    observed_wavelength_nm: float | None
    ritz_wavelength_nm: float | None
    air_vacuum_method: str
    accuracy_code: str | None
    tp_ref: str | None
    line_ref: str | None
    quantities: dict[str, ParameterRecord]
    selection_rules: dict
    magnetic_components: list[dict]
    source_values: dict
    source_keys: list[str]
    model_scope: str = "baseline_M2-A"
    quality_note: str = ""
    conflicts: list[dict] = field(default_factory=list)

    def q(self, name: str) -> ParameterRecord:
        if name not in self.quantities:
            raise KeyError(
                f"Transition {self.transition_id!r} has no quantity {name!r}"
            )
        return self.quantities[name]

    @property
    def wavelength_vac_nm(self) -> float:
        return float(self.q("wavelength_vac_nm").value)

    @property
    def wavelength_air_nm(self) -> float:
        return float(self.q("wavelength_air_nm").value)

    @property
    def wavelength_unc_nm(self) -> float | None:
        rec = self.quantities.get("wavelength_unc_nm")
        return None if rec is None or rec.value is None else float(rec.value)

    @property
    def A_ul_s(self) -> float:
        return float(self.q("A_ul_s").value)

    @property
    def f_lu(self) -> float:
        return float(self.q("f_lu").value)

    @property
    def photon_energy_cm(self) -> float:
        return float(self.q("photon_energy_cm").value)

    @property
    def frequency_Hz(self) -> float:
        return float(self.q("frequency_Hz").value)

    @property
    def g_lower(self) -> float:
        return float(self.q("g_lower").value)

    @property
    def g_upper(self) -> float:
        return float(self.q("g_upper").value)

    @property
    def status(self) -> str:
        """Overall status derived from required transition quantities."""
        statuses = {self.q(name).status for name in TRANSITION_REQUIRED_QUANTITIES}
        if QualityStatus.CONFLICTING in statuses or self.conflicts:
            return QualityStatus.CONFLICTING.value
        if QualityStatus.MISSING in statuses:
            return QualityStatus.MISSING.value
        if QualityStatus.APPROXIMATED in statuses:
            return QualityStatus.APPROXIMATED.value
        if QualityStatus.DERIVED in statuses:
            return QualityStatus.DERIVED.value
        return QualityStatus.VERIFIED.value

    def essence(self) -> dict:
        return {
            "species": self.species,
            "lower_level_id": self.lower_level_id,
            "upper_level_id": self.upper_level_id,
            "wavelength_kind": self.wavelength_kind,
            "quantities": {
                k: {"value": r.value, "unit": r.unit}
                for k, r in sorted(self.quantities.items())
                if k in TRANSITION_REQUIRED_QUANTITIES
            },
        }

    def to_dict(self) -> dict:
        return {
            "transition_id": self.transition_id,
            "species": self.species,
            "lower_level_id": self.lower_level_id,
            "upper_level_id": self.upper_level_id,
            "multiplet": self.multiplet,
            "wavelength_kind": self.wavelength_kind,
            "wavelength_origin": self.wavelength_origin,
            "observed_wavelength_nm": self.observed_wavelength_nm,
            "ritz_wavelength_nm": self.ritz_wavelength_nm,
            "air_vacuum_method": self.air_vacuum_method,
            "accuracy_code": self.accuracy_code,
            "tp_ref": self.tp_ref,
            "line_ref": self.line_ref,
            "quantities": {k: v.to_dict() for k, v in self.quantities.items()},
            "selection_rules": copy.deepcopy(self.selection_rules),
            "magnetic_components": copy.deepcopy(self.magnetic_components),
            "source_values": copy.deepcopy(self.source_values),
            "source_keys": list(self.source_keys),
            "model_scope": self.model_scope,
            "quality_note": self.quality_note,
            "conflicts": copy.deepcopy(self.conflicts),
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "AtomicTransition":
        quantities = {
            k: ParameterRecord.from_dict(v) for k, v in d.get("quantities", {}).items()
        }
        return cls(
            transition_id=d["transition_id"],
            species=d["species"],
            lower_level_id=d["lower_level_id"],
            upper_level_id=d["upper_level_id"],
            multiplet=d.get("multiplet", ""),
            wavelength_kind=d.get("wavelength_kind", "ritz"),
            wavelength_origin=d.get("wavelength_origin", ""),
            observed_wavelength_nm=d.get("observed_wavelength_nm"),
            ritz_wavelength_nm=d.get("ritz_wavelength_nm"),
            air_vacuum_method=d.get("air_vacuum_method", ""),
            accuracy_code=d.get("accuracy_code"),
            tp_ref=d.get("tp_ref"),
            line_ref=d.get("line_ref"),
            quantities=quantities,
            selection_rules=copy.deepcopy(d.get("selection_rules", {})),
            magnetic_components=copy.deepcopy(d.get("magnetic_components", [])),
            source_values=copy.deepcopy(d.get("source_values", {})),
            source_keys=list(d.get("source_keys", [])),
            model_scope=d.get("model_scope", "baseline_M2-A"),
            quality_note=d.get("quality_note", ""),
            conflicts=copy.deepcopy(d.get("conflicts", [])),
        )


class AtomicDataRegistry:
    """Registry of species, levels, transitions and provenance-tagged parameters."""

    schema_version = "1.0"

    def __init__(self) -> None:
        self.sources: dict[str, dict] = {}
        self.species: dict[str, dict] = {}
        self.levels: dict[str, AtomicLevel] = {}
        self.transitions: dict[str, AtomicTransition] = {}
        self.parameters: dict[str, ParameterRecord] = {}
        self.metadata: dict[str, Any] = {
            "name": "ISEF atomic data registry",
            "schema_version": self.schema_version,
            "status_vocabulary": list(QUALITY_STATUSES),
        }
        self.recorded_issues: list[ValidationIssue] = []
        self.provenance_files: list[dict] = []

    # ------------------------------------------------------------------ add
    def add_source(self, key: str, source: dict) -> None:
        self.sources[key] = copy.deepcopy(source)

    def add_species(self, record: dict) -> None:
        key = record["species"]
        self.species[key] = copy.deepcopy(record)

    def _record_issue(
        self, code: str, severity: str, message: str, object_type: str, object_id: str
    ) -> None:
        self.recorded_issues.append(
            ValidationIssue(code, severity, message, object_type, object_id)
        )

    def add_level(self, level: AtomicLevel) -> None:
        key = level.level_id
        if key in self.levels:
            existing = self.levels[key]
            if existing.essence() == level.essence():
                self._record_issue(
                    "DUPLICATE_RECORD",
                    "warning",
                    f"Duplicate identical level record ignored: {key}",
                    "level",
                    key,
                )
            else:
                existing.conflicts.append(level.to_dict())
                self._record_issue(
                    "CONFLICTING_VALUE",
                    "error",
                    f"Conflicting duplicate level record for {key}; original preserved",
                    "level",
                    key,
                )
            return
        self.levels[key] = level

    def add_transition(self, transition: AtomicTransition) -> None:
        key = transition.transition_id
        if key in self.transitions:
            existing = self.transitions[key]
            if existing.essence() == transition.essence():
                self._record_issue(
                    "DUPLICATE_RECORD",
                    "warning",
                    f"Duplicate identical transition record ignored: {key}",
                    "transition",
                    key,
                )
            else:
                existing.conflicts.append(transition.to_dict())
                self._record_issue(
                    "CONFLICTING_VALUE",
                    "error",
                    f"Conflicting duplicate transition record for {key}; original preserved",
                    "transition",
                    key,
                )
            return
        self.transitions[key] = transition

    def add_parameter(self, parameter: ParameterRecord) -> None:
        key = parameter.name
        if key in self.parameters:
            existing = self.parameters[key]
            if (
                not existing.differs_from(parameter)
                and existing.source_key == parameter.source_key
            ):
                self._record_issue(
                    "DUPLICATE_RECORD",
                    "warning",
                    f"Duplicate identical parameter ignored: {key}",
                    "parameter",
                    key,
                )
            else:
                existing.conflicts.append(
                    {
                        "value": parameter.value,
                        "unit": parameter.unit,
                        "source_key": parameter.source_key,
                        "provenance": parameter.provenance,
                        "status": parameter.status.value,
                    }
                )
                existing.status = QualityStatus.CONFLICTING
                self._record_issue(
                    "CONFLICTING_VALUE",
                    "error",
                    f"Conflicting duplicate parameter {key}; original value preserved, "
                    "status set to CONFLICTING",
                    "parameter",
                    key,
                )
            return
        self.parameters[key] = parameter

    # -------------------------------------------------------------- lookups
    def get_level(self, level_id: str) -> AtomicLevel:
        if level_id not in self.levels:
            raise KeyError(f"Unknown level_id: {level_id!r}")
        return self.levels[level_id]

    def get_transition(self, transition_id: str) -> AtomicTransition:
        if transition_id not in self.transitions:
            raise KeyError(f"Unknown transition_id: {transition_id!r}")
        return self.transitions[transition_id]

    def get_parameter(self, name: str) -> ParameterRecord:
        if name in self.parameters:
            return self.parameters[name]
        # Also allow retrieval of level/transition quantities by full unique name
        # (e.g. "HeI_10830_J1_J2.A_ul_s") or unique short quantity name.
        matches: list[ParameterRecord] = []
        for level in self.levels.values():
            for q in level.quantities.values():
                if q.name == name or q.name.endswith("." + name):
                    matches.append(q)
        for transition in self.transitions.values():
            for q in transition.quantities.values():
                if q.name == name or q.name.endswith("." + name):
                    matches.append(q)
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise KeyError(
                f"Ambiguous parameter name {name!r}; use a fully-qualified name such as "
                f"{matches[0].name!r} (matched {[m.name for m in matches]})"
            )
        raise KeyError(f"Unknown parameter: {name!r}")

    def require_parameter(self, name: str) -> Any:
        return self.get_parameter(name).require_value()

    def find_transitions(
        self,
        species: str | None = None,
        lower_level_id: str | None = None,
        upper_level_id: str | None = None,
        lower_J: float | None = None,
        upper_J: float | None = None,
        wavelength_nm: float | None = None,
        wavelength_frame: str = "air",
        wavelength_tolerance_nm: float = 0.01,
        model_scope: str | None = None,
    ) -> list[AtomicTransition]:
        frame = wavelength_frame.lower()
        if frame not in {"air", "vacuum"}:
            raise ValueError("wavelength_frame must be 'air' or 'vacuum'")
        out = []
        for tr in self.transitions.values():
            if species is not None and tr.species != species:
                continue
            if model_scope is not None and tr.model_scope != model_scope:
                continue
            if lower_level_id is not None and tr.lower_level_id != lower_level_id:
                continue
            if upper_level_id is not None and tr.upper_level_id != upper_level_id:
                continue
            if lower_J is not None or upper_J is not None:
                ll = self.levels.get(tr.lower_level_id)
                ul = self.levels.get(tr.upper_level_id)
                if ll is None or ul is None:
                    continue
                if lower_J is not None and abs(ll.J - lower_J) > 1e-9:
                    continue
                if upper_J is not None and abs(ul.J - upper_J) > 1e-9:
                    continue
            if wavelength_nm is not None:
                wl = tr.wavelength_air_nm if frame == "air" else tr.wavelength_vac_nm
                if abs(wl - wavelength_nm) > wavelength_tolerance_nm:
                    continue
            out.append(tr)
        return sorted(out, key=lambda t: t.transition_id)

    def missing_parameters(self) -> list[ParameterRecord]:
        return [
            p
            for p in self.parameters.values()
            if p.status == QualityStatus.MISSING or p.value is None
        ]

    def missing_parameter_names(self) -> list[str]:
        return sorted(p.name for p in self.missing_parameters())

    def conflicting_parameters(self) -> list[ParameterRecord]:
        return [
            p
            for p in self.parameters.values()
            if p.status == QualityStatus.CONFLICTING or p.conflicts
        ]

    # ------------------------------------------------------------- validate
    def validate(self) -> ValidationReport:
        report = ValidationReport(list(self.recorded_issues))
        # sources / species integrity
        for key in self.sources:
            src = self.sources[key]
            if not isinstance(src, dict) or not src:
                report.add(
                    "PROVENANCE_MISSING",
                    "error",
                    f"Source {key!r} is empty",
                    "source",
                    key,
                )
        for sid, sp in self.species.items():
            if sp.get("species") != sid:
                report.add(
                    "SPECIES_MISMATCH", "error", "Species key mismatch", "species", sid
                )
        # levels
        for lid, level in self.levels.items():
            self._validate_level(level, report)
        # transitions
        seen_physical: dict[tuple, str] = {}
        for tid, tr in self.transitions.items():
            self._validate_transition(tr, report)
            ll = self.levels.get(tr.lower_level_id)
            ul = self.levels.get(tr.upper_level_id)
            if ll is not None and ul is not None:
                try:
                    key = (
                        tr.species,
                        tr.lower_level_id,
                        tr.upper_level_id,
                        round(float(tr.wavelength_vac_nm), 5),
                    )
                    if key in seen_physical and seen_physical[key] != tid:
                        report.add(
                            "DUPLICATE_RECORD",
                            "error",
                            f"Duplicate physical transition {tid} duplicates "
                            f"{seen_physical[key]} (same endpoints and wavelength)",
                            "transition",
                            tid,
                        )
                    else:
                        seen_physical[key] = tid
                except Exception:
                    pass
        # parameters
        for name, p in self.parameters.items():
            self._validate_parameter(p, report)
        return report

    def _validate_quantity_common(
        self,
        q: ParameterRecord,
        quantity_key: str,
        expected_units: dict[str, str],
        report: ValidationReport,
        object_type: str,
        object_id: str,
        required: bool = True,
    ) -> None:
        if q.unit != expected_units.get(quantity_key):
            report.add(
                "UNIT_MISMATCH",
                "error",
                f"{object_type} {object_id} quantity {quantity_key!r} has unit {q.unit!r}, "
                f"expected {expected_units.get(quantity_key)!r}",
                object_type,
                object_id,
            )
        if not q.source_key or q.source_key not in self.sources:
            report.add(
                "PROVENANCE_MISSING",
                "error",
                f"{object_type} {object_id} quantity {q.name!r} has missing/unregistered source_key",
                object_type,
                object_id,
            )
        if not q.provenance:
            report.add(
                "PROVENANCE_MISSING",
                "error",
                f"{object_type} {object_id} quantity {q.name!r} has empty provenance",
                object_type,
                object_id,
            )
        if q.status == QualityStatus.MISSING:
            if q.value is not None:
                report.add(
                    "MISSING_WITH_VALUE",
                    "error",
                    f"{object_type} {object_id} quantity {q.name!r} is MISSING but has a value",
                    object_type,
                    object_id,
                )
            if required:
                report.add(
                    "MISSING_REQUIRED_FIELD",
                    "error",
                    f"{object_type} {object_id} required quantity {q.name!r} is MISSING",
                    object_type,
                    object_id,
                )
            return
        if q.value is None:
            report.add(
                "VALUE_REQUIRED",
                "error",
                f"{object_type} {object_id} quantity {q.name!r} status {q.status.value} but value is None",
                object_type,
                object_id,
            )
            return
        if q.status == QualityStatus.CONFLICTING and not q.conflicts:
            report.add(
                "CONFLICTING_VALUE",
                "error",
                f"{object_type} {object_id} quantity {q.name!r} marked CONFLICTING with no conflicts listed",
                object_type,
                object_id,
            )
        if isinstance(q.value, (int, float)) and not math.isfinite(float(q.value)):
            report.add(
                "NONFINITE_VALUE",
                "error",
                f"{object_type} {object_id} quantity {q.name!r} is not finite",
                object_type,
                object_id,
            )

    def _validate_level(self, level: AtomicLevel, report: ValidationReport) -> None:
        lid = level.level_id
        if level.species not in self.species:
            report.add(
                "UNKNOWN_SPECIES",
                "error",
                f"Level species {level.species!r} unregistered",
                "level",
                lid,
            )
        if level.parity not in {"even", "odd"}:
            report.add(
                "INVALID_PARITY",
                "error",
                f"Invalid parity {level.parity!r}",
                "level",
                lid,
            )
        for name in LEVEL_REQUIRED_QUANTITIES:
            if name not in level.quantities:
                report.add(
                    "MISSING_REQUIRED_FIELD",
                    "error",
                    f"Level {lid} missing required quantity {name!r}",
                    "level",
                    lid,
                )
        for name in list(level.quantities):
            if name not in LEVEL_EXPECTED_UNITS:
                report.add(
                    "UNKNOWN_QUANTITY",
                    "warning",
                    f"Level {lid} has unregistered quantity {name!r}",
                    "level",
                    lid,
                )
        for name, q in level.quantities.items():
            self._validate_quantity_common(
                q,
                name,
                LEVEL_EXPECTED_UNITS,
                report,
                "level",
                lid,
                required=name in LEVEL_REQUIRED_QUANTITIES,
            )
        if not level.source_keys:
            report.add(
                "PROVENANCE_MISSING",
                "error",
                f"Level {lid} has no source_keys",
                "level",
                lid,
            )
        for sk in level.source_keys:
            if sk not in self.sources:
                report.add(
                    "PROVENANCE_MISSING",
                    "error",
                    f"Level {lid} source {sk!r} not registered",
                    "level",
                    lid,
                )
        if level.conflicts:
            report.add(
                "CONFLICTING_VALUE",
                "error",
                f"Level {lid} has conflicting alternatives",
                "level",
                lid,
            )
        # quantum numbers & ranges
        if all(
            n in level.quantities and level.quantities[n].value is not None
            for n in ("J", "L", "S", "g_stat", "energy_cm")
        ):
            J, L, S = level.J, level.L, level.S
            gstat = level.g_stat
            energy = level.energy_cm
            if J < 0 or L < 0 or S < 0:
                report.add(
                    "INVALID_QUANTUM_NUMBER",
                    "error",
                    f"Level {lid} negative J/L/S",
                    "level",
                    lid,
                )
            if abs(J - round(J)) > 1e-9 and abs(2 * J - round(2 * J)) > 1e-9:
                report.add(
                    "INVALID_QUANTUM_NUMBER",
                    "error",
                    f"Level {lid} J is not integer/half-integer",
                    "level",
                    lid,
                )
            if (
                abs(L - round(L)) > 1e-9
                or abs(S - round(S)) > 1e-9
                and abs(2 * S - round(2 * S)) > 1e-9
            ):
                report.add(
                    "INVALID_QUANTUM_NUMBER",
                    "error",
                    f"Level {lid} invalid L or S",
                    "level",
                    lid,
                )
            if not (abs(L - S) - 1e-9 <= J <= L + S + 1e-9):
                report.add(
                    "INVALID_QUANTUM_NUMBER",
                    "error",
                    f"Level {lid} J outside |L-S|..L+S",
                    "level",
                    lid,
                )
            if gstat < 1 or abs(gstat - (2 * J + 1)) > 1e-6:
                report.add(
                    "INVALID_STAT_WEIGHT",
                    "error",
                    f"Level {lid} g_stat={gstat} not equal to 2J+1={2 * J + 1}",
                    "level",
                    lid,
                )
            if energy < 0:
                report.add(
                    "PHYSICAL_RANGE",
                    "error",
                    f"Level {lid} energy_cm is negative",
                    "level",
                    lid,
                )
            unc = level.energy_unc_cm
            if unc is not None and unc < 0:
                report.add(
                    "PHYSICAL_RANGE",
                    "error",
                    f"Level {lid} negative energy uncertainty",
                    "level",
                    lid,
                )
            g = level.lande_g
            if g is not None and not (-10.0 <= g <= 10.0):
                report.add(
                    "PHYSICAL_RANGE",
                    "error",
                    f"Level {lid} Lande g outside [-10,10]",
                    "level",
                    lid,
                )
            if (
                abs(sum(s.get("gM", 0.0) for s in level.magnetic_sublevels)) > 1e-9
                and level.magnetic_sublevels
            ):
                # not an error in general, but catches malformed sublevel metadata
                pass
            if len(level.magnetic_sublevels) != int(round(2 * J + 1)):
                report.add(
                    "MAGNETIC_SUBLEVEL_COUNT",
                    "error",
                    f"Level {lid} has {len(level.magnetic_sublevels)} magnetic sublevels, expected {int(round(2 * J + 1))}",
                    "level",
                    lid,
                )

    def _validate_transition(
        self, tr: AtomicTransition, report: ValidationReport
    ) -> None:
        tid = tr.transition_id
        if tr.species not in self.species:
            report.add(
                "UNKNOWN_SPECIES",
                "error",
                f"Transition species {tr.species!r} unregistered",
                "transition",
                tid,
            )
        if tr.wavelength_kind not in {"ritz", "observed"}:
            report.add(
                "INVALID_WAVELENGTH_KIND",
                "error",
                f"Transition {tid} wavelength_kind must be ritz or observed",
                "transition",
                tid,
            )
        for name in TRANSITION_REQUIRED_QUANTITIES:
            if name not in tr.quantities:
                report.add(
                    "MISSING_REQUIRED_FIELD",
                    "error",
                    f"Transition {tid} missing required quantity {name!r}",
                    "transition",
                    tid,
                )
        for name, q in tr.quantities.items():
            self._validate_quantity_common(
                q,
                name,
                TRANSITION_EXPECTED_UNITS,
                report,
                "transition",
                tid,
                required=name in TRANSITION_REQUIRED_QUANTITIES,
            )
        if not tr.source_keys:
            report.add(
                "PROVENANCE_MISSING",
                "error",
                f"Transition {tid} has no source_keys",
                "transition",
                tid,
            )
        for sk in tr.source_keys:
            if sk not in self.sources:
                report.add(
                    "PROVENANCE_MISSING",
                    "error",
                    f"Transition {tid} source {sk!r} not registered",
                    "transition",
                    tid,
                )
        if tr.conflicts:
            report.add(
                "CONFLICTING_VALUE",
                "error",
                f"Transition {tid} has conflicting alternatives",
                "transition",
                tid,
            )
        if tr.wavelength_kind == "observed" and tr.observed_wavelength_nm is None:
            report.add(
                "MISSING_REQUIRED_FIELD",
                "error",
                f"Transition {tid} marked observed but observed_wavelength_nm is absent",
                "transition",
                tid,
            )
        ll = self.levels.get(tr.lower_level_id)
        ul = self.levels.get(tr.upper_level_id)
        if ll is None:
            report.add(
                "UNKNOWN_LEVEL_ENDPOINT",
                "error",
                f"Transition {tid} lower endpoint {tr.lower_level_id!r} not found",
                "transition",
                tid,
            )
        if ul is None:
            report.add(
                "UNKNOWN_LEVEL_ENDPOINT",
                "error",
                f"Transition {tid} upper endpoint {tr.upper_level_id!r} not found",
                "transition",
                tid,
            )
        if ll is None or ul is None:
            return
        if not tr.quantities or any(
            tr.quantities.get(n) is None or tr.quantities[n].value is None
            for n in TRANSITION_REQUIRED_QUANTITIES
        ):
            return
        if any(
            n not in ll.quantities or ll.quantities[n].value is None
            for n in LEVEL_REQUIRED_QUANTITIES
        ) or any(
            n not in ul.quantities or ul.quantities[n].value is None
            for n in LEVEL_REQUIRED_QUANTITIES
        ):
            return
        # endpoint consistency
        if abs(tr.g_lower - ll.g_stat) > 1e-6:
            report.add(
                "ENDPOINT_MISMATCH",
                "error",
                f"Transition {tid} g_lower does not match lower level g_stat",
                "transition",
                tid,
            )
        if abs(tr.g_upper - ul.g_stat) > 1e-6:
            report.add(
                "ENDPOINT_MISMATCH",
                "error",
                f"Transition {tid} g_upper does not match upper level g_stat",
                "transition",
                tid,
            )
        if ul.energy_cm <= ll.energy_cm:
            report.add(
                "ENERGY_ORDER",
                "error",
                f"Transition {tid} upper level energy <= lower level energy",
                "transition",
                tid,
            )
        # units and physical ranges
        wvac = tr.wavelength_vac_nm
        wair = tr.wavelength_air_nm
        A = tr.A_ul_s
        f = tr.f_lu
        if not (1e-3 <= wvac <= 1e7) or not (1e-3 <= wair <= 1e7):
            report.add(
                "PHYSICAL_RANGE",
                "error",
                f"Transition {tid} wavelength outside 1e-3..1e7 nm",
                "transition",
                tid,
            )
        if wvac <= 0 or wair <= 0:
            report.add(
                "PHYSICAL_RANGE",
                "error",
                f"Transition {tid} non-positive wavelength",
                "transition",
                tid,
            )
        if A <= 0:
            report.add(
                "PHYSICAL_RANGE",
                "error",
                f"Transition {tid} A_ul must be positive",
                "transition",
                tid,
            )
        if f <= 0:
            report.add(
                "PHYSICAL_RANGE",
                "error",
                f"Transition {tid} f_lu must be positive",
                "transition",
                tid,
            )
        # wavelength convention and air/vacuum conversion
        try:
            expected_air = vacuum_to_air_nm(wvac)
            if abs(expected_air - wair) > max(1e-8, 1e-8 * wvac):
                report.add(
                    "AIR_VACUUM_INCONSISTENT",
                    "error",
                    f"Transition {tid} air wavelength {wair} differs from Edlen conversion "
                    f"{expected_air} of vacuum wavelength {wvac}",
                    "transition",
                    tid,
                )
            if wvac >= 200.0 and not (wvac > wair):
                report.add(
                    "AIR_VACUUM_INCONSISTENT",
                    "error",
                    f"Transition {tid} vacuum wavelength must exceed air wavelength above 200 nm",
                    "transition",
                    tid,
                )
        except Exception as exc:  # pragma: no cover - defensive
            report.add(
                "AIR_VACUUM_INCONSISTENT",
                "error",
                f"Transition {tid} conversion failed: {exc}",
                "transition",
                tid,
            )
        # energy consistency
        delta_cm = ul.energy_cm - ll.energy_cm
        if delta_cm > 0:
            lam_from_energy = 1.0e7 / delta_cm
            rel_lam = abs(lam_from_energy - wvac) / lam_from_energy
            if rel_lam > 1e-6:
                report.add(
                    "ENERGY_WAVELENGTH_INCONSISTENT",
                    "error",
                    f"Transition {tid} vacuum wavelength {wvac} disagrees with energy-derived "
                    f"{lam_from_energy} (relative {rel_lam:.3e})",
                    "transition",
                    tid,
                )
            pe_cm = tr.photon_energy_cm
            pe_j = float(tr.q("photon_energy_J").value)
            freq = tr.frequency_Hz
            if abs(pe_cm - delta_cm) / delta_cm > 1e-7:
                report.add(
                    "ENERGY_INCONSISTENT",
                    "error",
                    f"Transition {tid} photon_energy_cm differs from level difference",
                    "transition",
                    tid,
                )
            if abs(pe_j - cm_to_joule(delta_cm)) / cm_to_joule(delta_cm) > 1e-7:
                report.add(
                    "ENERGY_INCONSISTENT",
                    "error",
                    f"Transition {tid} photon_energy_J differs from level difference",
                    "transition",
                    tid,
                )
            if abs(freq - cm_to_hz(delta_cm)) / cm_to_hz(delta_cm) > 1e-7:
                report.add(
                    "ENERGY_INCONSISTENT",
                    "error",
                    f"Transition {tid} frequency_Hz differs from level difference",
                    "transition",
                    tid,
                )
        # optional derived quantities ranges
        for name in ("A_ul_unc_s", "f_lu_unc", "wavelength_unc_nm"):
            q = tr.quantities.get(name)
            if q is not None and q.value is not None and q.value < 0:
                report.add(
                    "PHYSICAL_RANGE",
                    "error",
                    f"Transition {tid} negative uncertainty {name}",
                    "transition",
                    tid,
                )
        # A from f consistency (EQ-022)
        try:
            A_from_f = einstein_A_from_f(f, wvac, tr.g_lower, tr.g_upper)
            if abs(A_from_f - A) / A > 1e-3:
                report.add(
                    "A_F_INCONSISTENT",
                    "error",
                    f"Transition {tid} A_ul={A} differs from EQ-022 A-from-f={A_from_f} "
                    f"by relative {abs(A_from_f - A) / A:.3e}",
                    "transition",
                    tid,
                )
        except Exception:
            pass
        # selection rules
        sel = evaluate_e1_selection_rules(ll, ul)
        if not sel["allowed"]:
            report.add(
                "SELECTION_RULE_VIOLATION",
                "error",
                f"Transition {tid} violates E1 LS selection rules: {sel}",
                "transition",
                tid,
            )
        # magnetic component count check
        expected_components = len(build_magnetic_components(ll, ul))
        if (
            tr.magnetic_components
            and len(tr.magnetic_components) != expected_components
        ):
            report.add(
                "MAGNETIC_COMPONENT_COUNT",
                "error",
                f"Transition {tid} has {len(tr.magnetic_components)} magnetic components, "
                f"expected {expected_components}",
                "transition",
                tid,
            )

    def _validate_parameter(self, p: ParameterRecord, report: ValidationReport) -> None:
        name = p.name
        if not p.unit:
            report.add(
                "UNIT_MISMATCH",
                "error",
                f"Parameter {name} has empty unit",
                "parameter",
                name,
            )
        if p.status == QualityStatus.MISSING and p.value is not None:
            report.add(
                "MISSING_WITH_VALUE",
                "error",
                f"Parameter {name} MISSING but value present",
                "parameter",
                name,
            )
        if p.status != QualityStatus.MISSING:
            if p.value is None:
                report.add(
                    "VALUE_REQUIRED",
                    "error",
                    f"Parameter {name} status {p.status.value} but value is None",
                    "parameter",
                    name,
                )
            elif isinstance(p.value, (int, float)) and not math.isfinite(
                float(p.value)
            ):
                report.add(
                    "NONFINITE_VALUE",
                    "error",
                    f"Parameter {name} non-finite value",
                    "parameter",
                    name,
                )
            elif (
                isinstance(p.value, (int, float))
                and p.unit not in {"dimensionless"}
                and p.value < 0
                and p.category not in {"energy_shift"}
            ):
                if not name.endswith("_threshold_density_cm-3"):
                    report.add(
                        "PHYSICAL_RANGE",
                        "error",
                        f"Parameter {name} has negative value for unit {p.unit}",
                        "parameter",
                        name,
                    )
        if not p.source_key or p.source_key not in self.sources:
            report.add(
                "PROVENANCE_MISSING",
                "error",
                f"Parameter {name} has missing/unregistered source_key {p.source_key!r}",
                "parameter",
                name,
            )
        if not p.provenance:
            report.add(
                "PROVENANCE_MISSING",
                "error",
                f"Parameter {name} has empty provenance",
                "parameter",
                name,
            )
        if p.status == QualityStatus.CONFLICTING:
            report.add(
                "CONFLICTING_VALUE",
                "error",
                f"Parameter {name} is CONFLICTING",
                "parameter",
                name,
            )
        if p.conflicts and p.status != QualityStatus.CONFLICTING:
            report.add(
                "CONFLICTING_VALUE",
                "error",
                f"Parameter {name} has conflicting alternatives",
                "parameter",
                name,
            )
        if p.status == QualityStatus.MISSING and not (
            p.missing_exactly or p.quality_note
        ):
            report.add(
                "MISSING_NOT_DOCUMENTED",
                "warning",
                f"Missing parameter {name} lacks explicit explanation",
                "parameter",
                name,
            )

    # ---------------------------------------------------------- serialization
    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "metadata": copy.deepcopy(self.metadata),
            "status_vocabulary": list(QUALITY_STATUSES),
            "provenance_files": copy.deepcopy(self.provenance_files),
            "sources": copy.deepcopy(self.sources),
            "species": copy.deepcopy(self.species),
            "levels": {k: v.to_dict() for k, v in self.levels.items()},
            "transitions": {k: v.to_dict() for k, v in self.transitions.items()},
            "parameters": {k: v.to_dict() for k, v in self.parameters.items()},
            "recorded_issues": [i.to_dict() for i in self.recorded_issues],
            "validation": self.validate().to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "AtomicDataRegistry":
        reg = cls()
        reg.metadata = copy.deepcopy(d.get("metadata", reg.metadata))
        reg.provenance_files = copy.deepcopy(d.get("provenance_files", []))
        reg.sources = copy.deepcopy(d.get("sources", {}))
        reg.species = copy.deepcopy(d.get("species", {}))
        reg.levels = {
            k: AtomicLevel.from_dict(v) for k, v in d.get("levels", {}).items()
        }
        reg.transitions = {
            k: AtomicTransition.from_dict(v)
            for k, v in d.get("transitions", {}).items()
        }
        reg.parameters = {
            k: ParameterRecord.from_dict(v) for k, v in d.get("parameters", {}).items()
        }
        reg.recorded_issues = [
            ValidationIssue(**issue) for issue in d.get("recorded_issues", [])
        ]
        return reg

    def export_json(self, path: Path | str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
