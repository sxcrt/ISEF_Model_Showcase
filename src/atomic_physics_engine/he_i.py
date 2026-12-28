"""Stable Python interface for the He I 10830 A atomic model."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from .errors import MissingDataError
from .model_builder import AtomicModelBuilder
from .quantities import ParameterRecord, QualityStatus, ValidationReport
from .registry import AtomicDataRegistry, AtomicLevel, AtomicTransition


class HeIModel:
    """Baseline M2-A He I 10830 A structured atomic model.

    Can be built directly from read-only ExoData inputs or loaded from the
    exported machine-readable JSON model without ExoData access.
    """

    def __init__(self, registry: AtomicDataRegistry, payload: dict[str, Any]):
        self.registry = registry
        self.payload = copy.deepcopy(payload)
        self.model_id = payload.get("model_id", "he_i_10830_m2a_nist")
        self.mode = payload.get("mode", "M2-A")
        self.species = payload.get("species", "He I")

    # ------------------------------------------------------------ properties
    @property
    def levels(self) -> dict[str, AtomicLevel]:
        return {
            k: v
            for k, v in self.registry.levels.items()
            if v.model_scope == "baseline_M2-A"
        }

    @property
    def transitions(self) -> dict[str, AtomicTransition]:
        return {
            k: v
            for k, v in self.registry.transitions.items()
            if v.model_scope == "baseline_M2-A"
        }

    @property
    def terms(self) -> list[dict]:
        return copy.deepcopy(self.payload.get("terms", []))

    @property
    def parameters(self) -> dict[str, ParameterRecord]:
        return self.registry.parameters

    @property
    def collision_parameters(self) -> dict[str, dict]:
        return copy.deepcopy(self.payload.get("collision_parameters", {}))

    @property
    def derived_quantities(self) -> dict:
        return copy.deepcopy(self.payload.get("derived_quantities", {}))

    @property
    def hazel_reference(self) -> dict:
        return copy.deepcopy(self.payload.get("hazel_reference", {}))

    @property
    def extended_benchmark(self) -> dict:
        return copy.deepcopy(self.payload.get("extended_benchmark", {}))

    @property
    def missing_data_analysis(self) -> list[dict]:
        return copy.deepcopy(self.payload.get("missing_data_analysis", []))

    @property
    def provenance_files(self) -> list[dict]:
        return copy.deepcopy(self.payload.get("provenance_files", []))

    @property
    def requirement_coverage(self) -> list[dict]:
        return copy.deepcopy(self.payload.get("requirement_coverage", []))

    # -------------------------------------------------------------- lookups
    def get_level(self, level_id: str) -> AtomicLevel:
        return self.registry.get_level(level_id)

    def get_transition(self, transition_id: str) -> AtomicTransition:
        return self.registry.get_transition(transition_id)

    def get_parameter(self, name: str) -> ParameterRecord:
        return self.registry.get_parameter(name)

    def get_level_parameter(self, level_id: str, quantity: str) -> ParameterRecord:
        return self.get_level(level_id).q(quantity)

    def get_transition_parameter(
        self, transition_id: str, quantity: str
    ) -> ParameterRecord:
        return self.get_transition(transition_id).q(quantity)

    def require_parameter(self, name: str) -> Any:
        return self.get_parameter(name).require_value()

    def magnetic_sublevels(self, level_id: str) -> list[dict]:
        return copy.deepcopy(self.get_level(level_id).magnetic_sublevels)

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
    ) -> list[AtomicTransition]:
        return self.registry.find_transitions(
            species=species if species is not None else "He I",
            lower_level_id=lower_level_id,
            upper_level_id=upper_level_id,
            lower_J=lower_J,
            upper_J=upper_J,
            wavelength_nm=wavelength_nm,
            wavelength_frame=wavelength_frame,
            wavelength_tolerance_nm=wavelength_tolerance_nm,
            model_scope="baseline_M2-A",
        )

    def get_transition_by_wavelength(
        self,
        wavelength_nm: float,
        frame: str = "air",
        tolerance_nm: float = 0.01,
    ) -> AtomicTransition:
        matches = self.find_transitions(
            wavelength_nm=wavelength_nm,
            wavelength_frame=frame,
            wavelength_tolerance_nm=tolerance_nm,
        )
        if not matches:
            raise KeyError(
                f"No He I 10830 transition within {tolerance_nm} nm of {wavelength_nm} nm ({frame})"
            )
        if len(matches) > 1:
            raise KeyError(
                f"Multiple transitions within {tolerance_nm} nm of {wavelength_nm} nm ({frame}); "
                "reduce tolerance"
            )
        return matches[0]

    def get_transition_by_J(self, lower_J: float, upper_J: float) -> AtomicTransition:
        matches = self.find_transitions(lower_J=lower_J, upper_J=upper_J)
        if len(matches) != 1:
            raise KeyError(
                f"Expected one transition for J_l={lower_J}->J_u={upper_J}, found {len(matches)}"
            )
        return matches[0]

    # ---------------------------------------------------------- inspections
    def inspect_levels(self, include_benchmark: bool = False) -> list[dict]:
        levels = self.registry.levels.values()
        out = []
        for lv in levels:
            if not include_benchmark and lv.model_scope != "baseline_M2-A":
                continue
            out.append(
                {
                    "level_id": lv.level_id,
                    "species": lv.species,
                    "configuration": lv.configuration,
                    "term": lv.term,
                    "parity": lv.parity,
                    "J": lv.J,
                    "L": lv.L,
                    "S": lv.S,
                    "g_stat": lv.g_stat,
                    "energy_cm": lv.energy_cm,
                    "energy_unc_cm": lv.energy_unc_cm,
                    "lande_g": lv.lande_g,
                    "lande_g_status": lv.lande_g_status,
                    "n_magnetic_sublevels": len(lv.magnetic_sublevels),
                    "model_scope": lv.model_scope,
                }
            )
        return sorted(out, key=lambda x: (x["model_scope"], x["energy_cm"]))

    def inspect_transitions(self, include_benchmark: bool = False) -> list[dict]:
        out = []
        for tr in self.registry.transitions.values():
            if not include_benchmark and tr.model_scope != "baseline_M2-A":
                continue
            ll = self.registry.levels[tr.lower_level_id]
            ul = self.registry.levels[tr.upper_level_id]
            out.append(
                {
                    "transition_id": tr.transition_id,
                    "multiplet": tr.multiplet,
                    "lower_level_id": tr.lower_level_id,
                    "upper_level_id": tr.upper_level_id,
                    "lower_J": ll.J,
                    "upper_J": ul.J,
                    "wavelength_vac_nm": tr.wavelength_vac_nm,
                    "wavelength_air_nm": tr.wavelength_air_nm,
                    "wavelength_unc_nm": tr.wavelength_unc_nm,
                    "wavelength_kind": tr.wavelength_kind,
                    "observed_wavelength_nm": tr.observed_wavelength_nm,
                    "A_ul_s": tr.A_ul_s,
                    "f_lu": tr.f_lu,
                    "accuracy_code": tr.accuracy_code,
                    "status": tr.status,
                    "selection_rules_allowed": tr.selection_rules.get("allowed"),
                    "n_magnetic_components": len(tr.magnetic_components),
                    "model_scope": tr.model_scope,
                }
            )
        return sorted(out, key=lambda x: x["wavelength_vac_nm"])

    def list_parameter_names(self) -> list[str]:
        return sorted(self.registry.parameters)

    # ------------------------------------------------------------ validation
    def validate(self) -> ValidationReport:
        return self.registry.validate()

    def validate_completeness(self) -> dict:
        # Recompute baseline completeness from current registry & stored payload
        payload = self.payload
        baseline_levels = list(self.levels.values())
        baseline_trans = list(self.transitions.values())
        missing_required = []
        for lv in baseline_levels:
            for qname in ("J", "L", "S", "g_stat", "energy_cm", "lande_g"):
                q = lv.quantities.get(qname)
                if q is None or q.value is None or q.status == QualityStatus.MISSING:
                    missing_required.append(f"{lv.level_id}.{qname}")
        for tr in baseline_trans:
            for qname in (
                "wavelength_vac_nm",
                "wavelength_air_nm",
                "A_ul_s",
                "f_lu",
                "photon_energy_cm",
                "photon_energy_J",
                "frequency_Hz",
                "g_lower",
                "g_upper",
            ):
                q = tr.quantities.get(qname)
                if q is None or q.value is None or q.status == QualityStatus.MISSING:
                    missing_required.append(f"{tr.transition_id}.{qname}")
        documented_missing = sorted(
            p.name
            for p in self.registry.parameters.values()
            if p.status == QualityStatus.MISSING
        )
        conflicting = sorted(
            p.name
            for p in self.registry.parameters.values()
            if p.status == QualityStatus.CONFLICTING or p.conflicts
        )
        for lv in baseline_levels:
            conflicting.extend(
                f"{lv.level_id}.{k}"
                for k, q in lv.quantities.items()
                if q.status == QualityStatus.CONFLICTING or q.conflicts
            )
        for tr in baseline_trans:
            conflicting.extend(
                f"{tr.transition_id}.{k}"
                for k, q in tr.quantities.items()
                if q.status == QualityStatus.CONFLICTING or q.conflicts
            )
        status_counts: dict[str, int] = {}
        for p in self.registry.parameters.values():
            status_counts[p.status.value] = status_counts.get(p.status.value, 0) + 1
        for lv in baseline_levels:
            for q in lv.quantities.values():
                status_counts[q.status.value] = status_counts.get(q.status.value, 0) + 1
        for tr in baseline_trans:
            for q in tr.quantities.values():
                status_counts[q.status.value] = status_counts.get(q.status.value, 0) + 1
        return {
            "baseline_ready": len(missing_required) == 0 and len(conflicting) == 0,
            "baseline_scope": "M2-A two-term NIST He I 10830 atomic data model (collision-free baseline)",
            "required_levels": sorted(self.levels),
            "required_transitions": sorted(self.transitions),
            "missing_required_baseline_fields": sorted(missing_required),
            "documented_missing_parameters": documented_missing,
            "conflicting_parameters": sorted(conflicting),
            "status_counts": status_counts,
            "collision_model": "none",
            "limitations": copy.deepcopy(
                self.payload.get("completeness", {}).get("limitations", [])
            ),
        }

    def missing_parameters(self) -> list[ParameterRecord]:
        return self.registry.missing_parameters()

    def missing_parameter_names(self) -> list[str]:
        return sorted(p.name for p in self.missing_parameters())

    def report_missing(self) -> dict:
        return {
            "parameter_records": [p.to_dict() for p in self.missing_parameters()],
            "gap_analysis": self.missing_data_analysis,
            "collision_model": "none",
            "policy": "Missing parameters are status MISSING with value None. No invented values or silent zeros. "
            "require_parameter() raises MissingDataError for missing/conflicting parameters.",
        }

    def required_parameter_status(self) -> dict[str, str]:
        """Status of all baseline atomic quantities used by later solvers."""
        out = {}
        for lid, lv in self.levels.items():
            for name, q in lv.quantities.items():
                out[f"{lid}.{name}"] = q.status.value
        for tid, tr in self.transitions.items():
            for name, q in tr.quantities.items():
                out[f"{tid}.{name}"] = q.status.value
        return out

    # -------------------------------------------------------- serialization
    def to_dict(self) -> dict:
        payload = copy.deepcopy(self.payload)
        payload["validation"] = self.validate().to_dict()
        payload["completeness"] = self.validate_completeness()
        payload["parameters"] = {
            k: v.to_dict() for k, v in self.registry.parameters.items()
        }
        payload["provenance_files"] = copy.deepcopy(self.registry.provenance_files)
        payload["sources"] = copy.deepcopy(self.registry.sources)
        payload["species_records"] = copy.deepcopy(self.registry.species)
        payload["metadata"] = copy.deepcopy(self.registry.metadata)
        return payload

    def export_json(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "HeIModel":
        reg = AtomicDataRegistry()
        reg.metadata = copy.deepcopy(payload.get("metadata", reg.metadata))
        reg.sources = copy.deepcopy(payload.get("sources", {}))
        reg.species = copy.deepcopy(
            payload.get(
                "species_records",
                {
                    "He I": {
                        "species": "He I",
                        "element": "He",
                        "Z": 2,
                        "ionization_stage": 0,
                        "isotope": "4He",
                    }
                },
            )
        )
        reg.provenance_files = copy.deepcopy(payload.get("provenance_files", []))
        reg.levels = {
            k: AtomicLevel.from_dict(v) for k, v in payload.get("levels", {}).items()
        }
        reg.transitions = {
            k: AtomicTransition.from_dict(v)
            for k, v in payload.get("transitions", {}).items()
        }
        reg.parameters = {
            k: ParameterRecord.from_dict(v)
            for k, v in payload.get("parameters", {}).items()
        }
        reg.recorded_issues = []
        return cls(reg, payload)

    # ---------------------------------------------------------------- summary
    def summary(self) -> dict:
        return {
            "model_id": self.model_id,
            "mode": self.mode,
            "species": self.species,
            "isotope": self.payload.get("isotope"),
            "n_baseline_levels": len(self.levels),
            "n_baseline_transitions": len(self.transitions),
            "n_parameters": len(self.registry.parameters),
            "n_missing_parameters": len(self.missing_parameters()),
            "baseline_ready": self.validate_completeness()["baseline_ready"],
            "validation_ok": self.validate().ok,
            "n_provenance_files": len(self.provenance_files),
        }


def build_he_i_10830_model(
    exodata_root: Path | str | None = None, verify: bool = True
) -> HeIModel:
    """Build the He I 10830 model from read-only primary reference inputs.

    Disabled in this showcase because raw NIST SRD snapshots and the full
    ExoData database are not redistributed. Use ``load_model(path)`` with the
    packaged model JSON instead.
    """
    builder = AtomicModelBuilder(exodata_root=exodata_root, verify=verify)
    registry, payload = builder.build()
    return HeIModel(registry, payload)


def load_model(
    path: Path | str | None = None,
    exodata_root: Path | str | None = None,
    verify: bool = True,
) -> HeIModel:
    """Load an exported He I model JSON, or build it if no path is supplied.

    The showcase supplies ``data/he_i_10830_atomic_model.json``; rebuilding
    from primary NIST/ExoData snapshots is not supported without those raw
    inputs.
    """
    if path is None:
        return build_he_i_10830_model(exodata_root=exodata_root, verify=verify)
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return HeIModel.from_dict(payload)


load_he_i_10830_model = load_model
