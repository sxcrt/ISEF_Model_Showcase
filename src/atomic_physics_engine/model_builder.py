"""Build the atomic-data registry and the baseline He I 10830 A atomic model."""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .errors import ProvenanceError
from .constants import (
    BOHR_MAGNETON,
    PLANCK_CONSTANT,
    REDUCED_PLANCK_CONSTANT,
    SPEED_OF_LIGHT,
    ELEMENTARY_CHARGE,
    bohr_radius_m,
    constants_manifest,
    larmor_frequency_per_tesla,
)
from .hazel import (
    parse_hazel_atom_file,
    parse_hazel_io_py_source,
    verify_hazel_atom_vs_hardcoded,
)
from .provenance import (
    ALLOWED_EXODATA_FILES,
    ExoDataAccess,
    Provenance,
    sha256_file,
)
from .quantities import ParameterRecord, QualityStatus, ValidationIssue
from .readers import (
    COLLISION_NOTES_REL,
    COLLISION_TABLE_REL,
    DERIVED_HE_I_10830_REL,
    DERIVED_VERIFIED_REL,
    HAZEL_ATOM_REL,
    HAZEL_IO_PY_REL,
    NIST_HE_I_10830_REL,
    NIST_HE_I_LEVELS_HTML_REL,
    REGIMES_REL,
    db_level_rows_to_metadata,
    nist_html_contains_level_energy,
    parse_collision_table,
    parse_derived_he_i_table,
    parse_derived_verified_he_i_rows,
    parse_nist_he_i_10830_csv,
    read_he_i_levels_from_db,
)
from .registry import (
    AtomicDataRegistry,
    AtomicLevel,
    AtomicTransition,
    build_magnetic_components,
    evaluate_e1_selection_rules,
)
from .units import (
    cm_to_hz,
    cm_to_joule,
    einstein_A_from_f,
    vacuum_to_air_nm,
)

SOURCE_KEYS = {
    "nist_lines": "NIST_ASD_HeI_10830_CSV",
    "nist_levels": "NIST_ASD_HeI_levels_DB",
    "derived_999": "EXODATA_derived_HeI_999",
    "derived_997": "EXODATA_derived_verified_997",
    "collisions": "EXODATA_collision_1001",
    "collision_notes": "EXODATA_collision_notes_1002",
    "regimes": "EXODATA_hanle_regimes_1000",
    "hazel_atom": "HAZEL2_helium_atom",
    "hazel_io_py": "HAZEL2_io_py",
    "requirements": "SCIENTIFIC_REQUIREMENTS",
    "codata": "CODATA_2022",
}

TERM_LETTERS = {"S": 0, "P": 1, "D": 2, "F": 3, "G": 4, "H": 5, "I": 6, "K": 7}
LETTERS_FROM_L = {v: k for k, v in TERM_LETTERS.items()}


def normalize_configuration(raw: str) -> str:
    return str(raw).replace(".", "").replace(" ", "")


def term_letter_from_raw(term_raw: str) -> str:
    cleaned = str(term_raw).replace(" ", "")
    m = re.search(r"([SPDFGHIK])", cleaned)
    if not m:
        raise ValueError(f"Cannot parse LS term letter from {term_raw!r}")
    return m.group(1)


def multiplicity_from_raw(term_raw: str) -> int:
    cleaned = str(term_raw).replace(" ", "")
    m = re.match(r"(\d+)", cleaned)
    if not m:
        raise ValueError(f"Cannot parse multiplicity from {term_raw!r}")
    return int(m.group(1))


def parity_from_term_raw(term_raw: str) -> str:
    return (
        "odd"
        if ("°" in term_raw or "*" in term_raw or "o" == term_raw.strip().lower())
        else "even"
    )


def principal_n_from_configuration(config: str) -> int:
    norm = normalize_configuration(config)
    matches = re.findall(r"(\d+)[spdfghik]", norm)
    if not matches:
        raise ValueError(
            f"Cannot parse principal quantum number from config {config!r}"
        )
    return int(matches[-1])


def term_label_from_nist(conf_raw: str, term_raw: str) -> str:
    n = principal_n_from_configuration(conf_raw)
    mult = multiplicity_from_raw(term_raw)
    letter = term_letter_from_raw(term_raw)
    return f"{n}^{mult}{letter}"


def ls_lande_g(L: float, S: float, J: float) -> float:
    if J == 0:
        return 0.0
    return 1.0 + (J * (J + 1.0) + S * (S + 1.0) - L * (L + 1.0)) / (2.0 * J * (J + 1.0))


class AtomicModelBuilder:
    def __init__(self, exodata_root: Path | str | None = None, verify: bool = True):
        raise ProvenanceError(
            "Rebuilding the atomic model from primary NIST/ExoData snapshots is "
            "disabled in this showcase: raw NIST SRD snapshots (file ids 165/174) "
            "and the full ExoData database are not redistributed. Use the "
            "packaged model through load_model('data/he_i_10830_atomic_model.json')."
        )

    def _legacy_init(self, exodata_root: Path | str | None = None, verify: bool = True):
        self.access = ExoDataAccess(exodata_root, verify=verify)
        self.registry = AtomicDataRegistry()
        self.program_root = Path(__file__).resolve().parents[2]  # repository root
        self.workspace_root = self.program_root.parent
        self.source_provenance: dict[str, Provenance] = {}
        self._register_sources()

    # ---------------------------------------------------------- provenance
    def _prov_for(
        self,
        source_key: str,
        *,
        target: str | None = None,
        method: str | None = None,
        depends_on: list[str] | None = None,
        notes: str | None = None,
        extra: dict | None = None,
    ) -> dict:
        src = self.registry.sources.get(source_key, {"source_key": source_key})
        prov = {
            "source_key": source_key,
            "reference": src.get("reference"),
            "files": src.get("files", []),
            "database": src.get("database"),
            "url": src.get("url"),
            "method": method,
            "depends_on": list(depends_on or []),
            "notes": notes,
            "target": target,
        }
        if extra:
            prov.update(extra)
        return prov

    def _register_sources(self) -> None:
        reg = self.registry
        # Verified ExoData files
        file_sources = [
            (SOURCE_KEYS["nist_lines"], NIST_HE_I_10830_REL),
            (SOURCE_KEYS["nist_levels"], NIST_HE_I_LEVELS_HTML_REL),
            (SOURCE_KEYS["derived_999"], DERIVED_HE_I_10830_REL),
            (SOURCE_KEYS["derived_997"], DERIVED_VERIFIED_REL),
            (SOURCE_KEYS["collisions"], COLLISION_TABLE_REL),
            (SOURCE_KEYS["collision_notes"], COLLISION_NOTES_REL),
            (SOURCE_KEYS["regimes"], REGIMES_REL),
            (SOURCE_KEYS["hazel_atom"], HAZEL_ATOM_REL),
            (SOURCE_KEYS["hazel_io_py"], HAZEL_IO_PY_REL),
        ]
        verified_by_rel: dict[str, Provenance] = {}
        for key, rel in file_sources:
            prov = self.access.verified_provenance(rel)
            verified_by_rel[rel] = prov
            self.source_provenance[key] = prov
            info = ALLOWED_EXODATA_FILES[rel]
            reg.add_source(
                key,
                {
                    "source_key": key,
                    "source_type": f"ExoData registered {info['format']} file (read-only)",
                    "reference": info["reference"],
                    "url": info.get("url"),
                    "files": [prov.to_dict()],
                    "notes": info["role"],
                },
            )

        # Database-backed NIST levels source (read-only SQLite + verified raw HTML)
        html_prov = verified_by_rel[NIST_HE_I_LEVELS_HTML_REL]
        reg.add_source(
            SOURCE_KEYS["nist_levels"],
            {
                "source_key": SOURCE_KEYS["nist_levels"],
                "source_type": "ExoData SQLite atomic_levels (read-only) + verified NIST ASD HTML snapshot",
                "reference": "NIST Atomic Spectra Database (ASD) 5.12, DOI 10.18434/T4W30F; "
                "ExoData source_id=6, atomic_levels rows for He I",
                "url": "https://physics.nist.gov/asd",
                "database": "ExoData/data/database/exodata.sqlite opened sqlite mode=ro, PRAGMA query_only=ON",
                "files": [html_prov.to_dict()],
                "notes": "Only selected He I terms queried read-only; full DB not copied. "
                "HTML notes Landé factors not available for He I in ASD; energy uncertainties from atomic_levels.",
                "html_content_checks": [],
            },
        )
        # scientific requirements registry identifiers (internal specification not bundled)
        reg.add_source(
            SOURCE_KEYS["requirements"],
            {
                "source_key": SOURCE_KEYS["requirements"],
                "source_type": "scientific requirements registry (internal specification not included)",
                "reference": "Scientific requirements registry identifiers (internal specification not included in showcase)",
                "files": [],
                "notes": "Requirement identifiers retained for missing-data analysis and model-coverage tracking; source specification not included.",
            },
        )
        reg.add_source(
            SOURCE_KEYS["codata"],
            {
                "source_key": SOURCE_KEYS["codata"],
                "source_type": "CODATA 2022 constants",
                "reference": constants_manifest()["source"],
                "url": "https://physics.nist.gov/cuu/Constants/",
                "notes": "Unit conversions and derived radiative quantities.",
            },
        )
        reg.provenance_files = [
            p.to_dict() for p in self.access.all_verified_provenance()
        ]
        reg.add_species(
            {
                "species": "He I",
                "element": "He",
                "Z": 2,
                "ionization_stage": 0,
                "isotope": "4He",
                "nuclear_spin_assumption": "4He I = 0; 3He neglected",
                "description": "Neutral helium-4, He I, triplet 2^3S-2^3P 10830 A system",
            }
        )
        reg.metadata.update(
            {
                "generated_utc": "2026-12-23",  # fixed build date for deterministic artifact hashes
                "exodata_root": str(self.access.root),
                "source_allowlist": sorted(ALLOWED_EXODATA_FILES),
                "constants": constants_manifest(),
            }
        )

    # --------------------------------------------------------------- helper
    def _quantity(
        self,
        *,
        name: str,
        value: Any,
        unit: str,
        status: QualityStatus | str,
        source_key: str,
        target: str,
        category: str = "atomic",
        uncertainty: Any = None,
        uncertainty_unit: str | None = None,
        uncertainty_status: QualityStatus | str = QualityStatus.MISSING,
        uncertainty_note: str | None = None,
        method: str | None = None,
        depends_on: list[str] | None = None,
        quality_note: str | None = None,
        required_for: list[str] | None = None,
        missing_exactly: str | None = None,
        derivable: str | None = None,
        candidate_source: str | None = None,
        justified_approximation: str | None = None,
        impact: str | None = None,
    ) -> ParameterRecord:
        prov = self._prov_for(
            source_key,
            target=target,
            method=method,
            depends_on=depends_on,
            notes=quality_note,
        )
        return ParameterRecord(
            name=f"{target}.{name}" if target and not name.startswith(target) else name,
            value=value,
            unit=unit,
            status=status,
            source_key=source_key,
            provenance=prov,
            target=target,
            category=category,
            uncertainty=uncertainty,
            uncertainty_unit=uncertainty_unit,
            uncertainty_status=uncertainty_status,
            uncertainty_note=uncertainty_note,
            method=method,
            depends_on=list(depends_on or []),
            quality_note=quality_note,
            required_for=list(required_for or []),
            missing_exactly=missing_exactly,
            derivable=derivable,
            candidate_source=candidate_source,
            justified_approximation=justified_approximation,
            impact=impact,
        )

    # --------------------------------------------------------------- build
    def build(self) -> tuple[AtomicDataRegistry, dict[str, Any]]:
        reg = self.registry
        # Parse all verified raw sources first
        nist_text = self.access.read_text(NIST_HE_I_10830_REL)
        nist_rows = parse_nist_he_i_10830_csv(nist_text)
        derived_rows = parse_derived_he_i_table(
            self.access.read_text(DERIVED_HE_I_10830_REL)
        )
        verified_rows = parse_derived_verified_he_i_rows(
            self.access.read_text(DERIVED_VERIFIED_REL)
        )
        collision_rows = parse_collision_table(
            self.access.read_text(COLLISION_TABLE_REL)
        )
        collision_notes_text = self.access.read_text(COLLISION_NOTES_REL)
        regimes = self.access.read_json(REGIMES_REL)
        hazel_atom_text = self.access.read_text(HAZEL_ATOM_REL)
        hazel_io_text = self.access.read_text(HAZEL_IO_PY_REL)
        html_text = self.access.read_text(NIST_HE_I_LEVELS_HTML_REL)

        # NIST raw HTML independent content checks for baseline energy levels
        html_checks = []
        for energy in (
            159855.971776,
            169087.82825101,
            169086.84033581,
            169086.76391031,
        ):
            html_checks.append(
                {
                    "energy_cm": energy,
                    "found_in_raw_nist_html": nist_html_contains_level_energy(
                        html_text, energy
                    ),
                }
            )
        reg.sources[SOURCE_KEYS["nist_levels"]]["html_content_checks"] = html_checks
        if not all(c["found_in_raw_nist_html"] for c in html_checks):
            raise ValueError(
                "Raw NIST He I levels HTML failed independent energy content check"
            )

        # Query selected He I levels read-only
        selections = [
            ("1s2s", "3S"),
            ("1s2p", "3P°"),
            ("1s3s", "3S"),
            ("1s3p", "3P°"),
            ("1s3d", "3D"),
        ]
        db_rows = db_level_rows_to_metadata(
            read_he_i_levels_from_db(self.access, selections)
        )
        levels_by_signature: dict[tuple[str, str, float], AtomicLevel] = {}
        level_rows_by_id: dict[str, dict] = {}
        for row in db_rows:
            level = self._build_level(row)
            levels_by_signature[(level.configuration, level.term, level.J)] = level
            level_rows_by_id[level.level_id] = row
            reg.add_level(level)

        # Build baseline NIST transitions
        transitions = []
        for row, derived, verified in zip(nist_rows, derived_rows, verified_rows):
            tr = self._build_transition(row, derived, verified)
            transitions.append(tr)
            reg.add_transition(tr)
            self._crosscheck_transition(tr, derived, verified)
        # Check derived table row alignment by J/lower/upper, not just order
        for tr in transitions:
            matching = [
                r
                for r in derived_rows
                if abs(
                    float(r["lower_J"]) - self.registry.get_level(tr.lower_level_id).J
                )
                < 1e-9
                and abs(
                    float(r["upper_J"]) - self.registry.get_level(tr.upper_level_id).J
                )
                < 1e-9
            ]
            if len(matching) != 1:
                raise ValueError(
                    f"Derived He I table row not uniquely matched for {tr.transition_id}"
                )
        if len(nist_rows) != 3 or len(derived_rows) != 3:
            raise ValueError("Expected exactly 3 NIST/derived He I 10830 transitions")

        # Extended HAZEL benchmark model (M2-B): NIST levels already added with
        # benchmark scope; assemble HAZEL term-level lines as benchmark-only data.
        hazel_atom = parse_hazel_atom_file(hazel_atom_text)
        hazel_io = parse_hazel_io_py_source(hazel_io_text)
        hazel_self_check = verify_hazel_atom_vs_hardcoded(hazel_atom, hazel_io)
        extended_benchmark_lines = self._build_extended_benchmark_lines(hazel_atom)

        # Collision / depolarization / missing parameters
        self._build_collision_and_missing(collision_rows, collision_notes_text, regimes)

        # Derived quantities and model metadata
        derived_quantities = self._build_derived_quantities()
        terms_baseline = self._build_term_metadata(scope="baseline_M2-A")
        terms_extended = self._build_term_metadata(scope="benchmark_M2-B_HAZEL")
        hazel_comparison = self._build_hazel_comparison(
            hazel_atom, hazel_io, hazel_self_check, terms_extended
        )
        missing_analysis = self._build_missing_analysis()
        requirements_coverage = self._build_requirements_coverage(
            levels_by_signature, transitions
        )
        second_layer = self._build_handler_outputs()

        # Model payload (baseline model self-contained)
        baseline_levels = {
            k: v.to_dict()
            for k, v in reg.levels.items()
            if v.model_scope == "baseline_M2-A"
        }
        baseline_transitions = {
            k: v.to_dict()
            for k, v in reg.transitions.items()
            if v.model_scope == "baseline_M2-A"
        }
        all_parameters = {k: v.to_dict() for k, v in reg.parameters.items()}
        missing_records = [p.to_dict() for p in reg.missing_parameters()]
        collision_param_names = [
            k
            for k, p in reg.parameters.items()
            if p.category
            in {
                "collision",
                "depolarization",
                "photoionization",
                "recombination",
                "radiative",
            }
        ]
        collision_parameters = {k: all_parameters[k] for k in collision_param_names}
        payload: dict[str, Any] = {
            "schema_version": "1.0",
            "model_id": "he_i_10830_m2a_nist",
            "mode": "M2-A",
            "created_utc": "2026-12-23",  # fixed build date for deterministic artifact hashes
            "species": "He I",
            "element": "He",
            "ionization_stage": 0,
            "isotope": "4He",
            "nuclear_spin": 0,
            "scope": "Baseline two-term NIST 2^3S-2^3P multi-term atomic model for He I 10830 A; "
            "full fine-structure levels, magnetic sublevels, allowed E1 transitions and "
            "explicit provenance/status records. No density-matrix solver implemented.",
            "baseline_requirements": {
                "model_mode": "M2-A",
                "terms": ["2^3S", "2^3P"],
                "levels": "2^3S1 lower; 2^3P0,1,2 upper",
                "coherences": "full term-resolved density matrix structure including J-J' upper coherences; "
                "lower J=1 supports K=0,1,2; upper J=2 supports K=0..4",
                "collision_model": "none",
                "photoionization_recombination_model": "omitted; absolute metastable population not determined",
                "radiation_model": "not part of atomic data model; configurable radiation required by M3 (scientific requirements)",
            },
            "terms": terms_baseline,
            "levels": baseline_levels,
            "transitions": baseline_transitions,
            "parameters": all_parameters,
            "derived_quantities": derived_quantities,
            "collision_parameters": collision_parameters,
            "missing_parameters": missing_records,
            "missing_data_analysis": missing_analysis,
            "extended_benchmark": {
                "mode": "M2-B",
                "status": "BENCHMARK_ONLY",
                "description": "HAZEL-compatible five-term/four-line helium model; NIST level energies for "
                "3^3S/3^3P/3^3D are verified from local DB, but 3888/7065/5876 transition "
                "A/f values are HAZEL hardcoded benchmark values only (not NIST-verified).",
                "terms": terms_extended,
                "levels": {
                    k: v.to_dict()
                    for k, v in reg.levels.items()
                    if v.model_scope == "benchmark_M2-B_HAZEL"
                },
                "transitions": extended_benchmark_lines,
                "caution": "Not the default scientific baseline; do not use extended HAZEL values for "
                "quantitative exoplanet claims without NIST-verified transition data.",
            },
            "hazel_reference": {
                "helium_atom_parsed": hazel_atom,
                "io_py_hardcoded_parsed": hazel_io,
                "helium_atom_vs_io_py": hazel_self_check,
                "comparison_to_nist_baseline": hazel_comparison,
            },
            "requirement_coverage": requirements_coverage,
            "completeness": {},
            "validation": {},
            "provenance_files": reg.provenance_files,
            "provenance_manifest": self._build_provenance_manifest(),
            "sources": reg.sources,
            "species_records": reg.species,
            "metadata": reg.metadata,
        }
        # Validate registry & model completeness
        report = reg.validate()
        payload["validation"] = report.to_dict()
        completeness = self._build_completeness(reg, payload)
        payload["completeness"] = completeness
        payload["second_layer_check"] = second_layer
        if not report.ok:
            # keep report inspectable; raise a clear error with codes
            codes = report.codes("error")
            raise ValueError(f"Atomic registry validation failed: {codes}")
        self.registry.add_source(
            SOURCE_KEYS["codata"],
            reg.sources[SOURCE_KEYS["codata"]],
        )
        return reg, payload

    # -------------------------------------------------------------- levels
    def _build_level(self, row: dict) -> AtomicLevel:
        config_raw = row["configuration"]
        config = normalize_configuration(config_raw)
        term_raw = row["term"]
        term = term_label_from_nist(config_raw, term_raw)
        mult = multiplicity_from_raw(term_raw)
        S = (mult - 1) / 2.0
        letter = term_letter_from_raw(term_raw)
        L = float(TERM_LETTERS[letter])
        J = float(row["j_value"])
        g_stat = float(row["g_stat"])
        parity = parity_from_term_raw(term_raw)
        energy = float(row["level_cm"])
        energy_unc = None if row["level_unc_cm"] is None else float(row["level_unc_cm"])
        scope = "baseline_M2-A" if term.startswith("2^") else "benchmark_M2-B_HAZEL"
        level_id = f"HeI_{config}_{term.replace('^', '')}_J{int(round(J)) if abs(J - round(J)) < 1e-9 else J}"
        n = principal_n_from_configuration(config)
        target = level_id
        source_key = SOURCE_KEYS["nist_levels"]
        from .quantities import ParameterRecord  # local import for clarity

        def q(
            name,
            value,
            unit,
            status,
            *,
            method=None,
            depends_on=None,
            quality_note=None,
            uncertainty=None,
            uncertainty_status=QualityStatus.MISSING,
            missing_exactly=None,
            derivable=None,
            candidate_source=None,
            justified_approximation=None,
            impact=None,
            required_for=None,
            uncertainty_note=None,
        ):
            prov = self._prov_for(
                source_key,
                target=target,
                method=method,
                depends_on=depends_on,
                notes=quality_note,
            )
            return ParameterRecord(
                name=f"{target}.{name}",
                value=value,
                unit=unit,
                status=status,
                source_key=source_key,
                provenance=prov,
                target=target,
                category="atomic",
                uncertainty=uncertainty,
                uncertainty_unit=unit if uncertainty is not None else None,
                uncertainty_status=uncertainty_status,
                uncertainty_note=uncertainty_note,
                method=method,
                depends_on=list(depends_on or []),
                quality_note=quality_note,
                required_for=list(required_for or []),
                missing_exactly=missing_exactly,
                derivable=derivable,
                candidate_source=candidate_source,
                justified_approximation=justified_approximation,
                impact=impact,
            )

        quantities = {
            "J": q(
                "J",
                J,
                "dimensionless",
                QualityStatus.VERIFIED,
                quality_note="NIST ASD atomic_levels.j_value; exact integer/half-integer angular momentum",
            ),
            "L": q(
                "L",
                L,
                "dimensionless",
                QualityStatus.DERIVED,
                method="LS term letter parsed from NIST term symbol (S=0,P=1,D=2,F=3,...)",
                depends_on=["term_raw"],
                quality_note=f"Derived from NIST term {term_raw!r}",
            ),
            "S": q(
                "S",
                S,
                "dimensionless",
                QualityStatus.DERIVED,
                method="S=(multiplicity-1)/2 parsed from leading multiplicity in NIST term symbol",
                depends_on=["term_raw"],
                quality_note=f"Triplet multiplicity {mult} from NIST term {term_raw!r}",
            ),
            "g_stat": q(
                "g_stat",
                g_stat,
                "dimensionless",
                QualityStatus.VERIFIED,
                quality_note="NIST statistical weight g=2J+1",
            ),
            "energy_cm": q(
                "energy_cm",
                energy,
                "cm^-1",
                QualityStatus.VERIFIED,
                uncertainty=energy_unc,
                uncertainty_status=QualityStatus.VERIFIED
                if energy_unc is not None
                else QualityStatus.MISSING,
                quality_note="NIST ASD energy level (excitation energy, cm^-1); read from ExoData DB source_id=6",
            ),
            "energy_unc_cm": q(
                "energy_unc_cm",
                energy_unc if energy_unc is not None else None,
                "cm^-1",
                QualityStatus.VERIFIED
                if energy_unc is not None
                else QualityStatus.MISSING,
                method="NIST ASD level uncertainty relative to ionization limit (combine in quadrature with ground uncertainty for excitation energy; see NIST HTML note)",
                quality_note="Level uncertainty from NIST ASD; 2^3S-2^3P difference uncertainties are tiny compared with line widths",
                missing_exactly=None
                if energy_unc is not None
                else "NIST level uncertainty not present in ExoData atomic_levels row",
                impact=None
                if energy_unc is not None
                else "Cannot propagate level-energy uncertainty",
            ),
            "lande_g": q(
                "lande_g",
                ls_lande_g(L, S, J),
                "dimensionless",
                QualityStatus.DERIVED,
                method="LS-coupling Landé g_J = 1 + [J(J+1)+S(S+1)-L(L+1)]/[2J(J+1)] with g_L=1, g_S=2 (g_J=0 for J=0)",
                depends_on=["L", "S", "J"],
                quality_note="DERIVED LS-coupling estimate; NOT a measured Landé g. NIST ASD level query returned no Landé factors for He I (GAP-AT-01).",
                uncertainty=None,
                uncertainty_status=QualityStatus.MISSING,
                required_for=[
                    "M2 magnetic Hamiltonian",
                    "M6 Hanle/Zeeman",
                    "M7 synthesis",
                ],
                missing_exactly="measured He I Landé g-factor and its uncertainty not available in local NIST query",
                candidate_source="NIST ASD Landé g compilation/experimental Zeeman data; none returned in the acquired NIST levels query",
                justified_approximation="LS-coupling estimate with g_L=1, g_S=2 is the scientific-requirements baseline; configuration-mixing corrections may reach ~0.1% or more and are not quantified",
                impact="Zeeman/Hanle frequency scales and magnetic sensitivities inherit LS-coupling approximation; cannot claim measured g accuracy",
            ),
            "lande_g_uncertainty": q(
                "lande_g_uncertainty",
                None,
                "dimensionless",
                QualityStatus.MISSING,
                missing_exactly="No measured Landé g uncertainty; LS-coupling estimate is not an experimental uncertainty",
                required_for=["M2 magnetic Hamiltonian uncertainty budget"],
                impact="No rigorous Landé-g uncertainty propagation; sensitivity study needed",
                quality_note="Documented missing parameter tied to GAP-AT-01",
            ),
        }
        # Magnetic sublevels
        g = ls_lande_g(L, S, J)
        sublevels = []
        if abs(2 * J - round(2 * J)) < 1e-9:
            Mvals = [(-J + i) for i in range(int(round(2 * J + 1)))]
        else:
            Mvals = []
            m = -J
            while m <= J + 1e-9:
                Mvals.append(m)
                m += 1.0
        for M in Mvals:
            gM = g * M
            sublevels.append(
                {
                    "M": float(M),
                    "g_J_M": float(gM),
                    "weak_field_energy_shift_J_per_T": float(BOHR_MAGNETON.value * gM),
                    "weak_field_shift_Hz_per_T": float(
                        (BOHR_MAGNETON.value / PLANCK_CONSTANT.value) * gM
                    ),
                }
            )
        level = AtomicLevel(
            level_id=level_id,
            species="He I",
            element="He",
            ionization_stage=0,
            isotope="4He",
            configuration=config,
            configuration_raw=config_raw,
            term=term,
            term_raw=term_raw,
            parity=parity,
            quantities=quantities,
            magnetic_sublevels=sublevels,
            source_keys=[source_key],
            model_scope=scope,
            quality_note=(
                f"NIST ASD energy level row id={row['id']}, source_id={row['source_id']}, "
                f"configuration={config_raw!r}, term={term_raw!r}; "
                "Landé g is DERIVED LS-coupling estimate, not measured."
            ),
            conflicts=[],
        )
        return level

    def _find_level(self, config_raw: str, term_raw: str, J: float) -> AtomicLevel:
        config = normalize_configuration(config_raw)
        term = term_label_from_nist(config_raw, term_raw)
        for level in self.registry.levels.values():
            if (
                level.configuration == config
                and level.term == term
                and abs(level.J - J) < 1e-9
            ):
                return level
        raise KeyError(f"No level for config={config_raw!r}, term={term_raw!r}, J={J}")

    # ---------------------------------------------------------- transitions
    def _build_transition(
        self, row: dict, derived: dict, verified: dict
    ) -> AtomicTransition:
        ll = self._find_level(
            row["lower_config_raw"], row["lower_term_raw"], row["lower_J"]
        )
        ul = self._find_level(
            row["upper_config_raw"], row["upper_term_raw"], row["upper_J"]
        )
        transition_id = f"HeI_10830_J{int(round(ll.J))}_J{int(round(ul.J))}"
        target = transition_id
        wvac = float(row["wavelength_vac_nm_from_ritz_nm_field"])
        wair = float(vacuum_to_air_nm(wvac))
        wunc = float(row["wavelength_unc_nm_from_ritz_nm_field"])
        delta_cm = float(row["upper_energy_cm"] - row["lower_energy_cm"])
        freq = float(cm_to_hz(delta_cm))
        energy_j = float(cm_to_joule(delta_cm))
        A = float(row["A_ul_s"])
        f = float(row["f_lu"])
        gl, gu = float(row["g_lower"]), float(row["g_upper"])
        f_ul_signed = -(gl / gu) * f
        B_ul = (
            A
            * SPEED_OF_LIGHT.value**3
            / (8.0 * math.pi * PLANCK_CONSTANT.value * freq**3)
        )
        B_lu = (gu / gl) * B_ul
        # Derived reduced dipole & line strength from A (SI dipole)
        omega = 2.0 * math.pi * freq
        eps0 = 8.8541878188e-12
        hbar = REDUCED_PLANCK_CONSTANT.value
        d2 = A * 3.0 * math.pi * eps0 * hbar * SPEED_OF_LIGHT.value**3 * gu / (omega**3)
        d = math.sqrt(d2)
        ea0 = ELEMENTARY_CHARGE.value * bohr_radius_m()
        line_strength_au = d2 / (ea0 * ea0)
        A_from_f = einstein_A_from_f(f, wvac, gl, gu)
        delta_g = float(ul.lande_g - ll.lande_g)
        source_key = SOURCE_KEYS["nist_lines"]

        # quantities
        def q(
            name,
            value,
            unit,
            status,
            *,
            method=None,
            depends_on=None,
            quality_note=None,
            uncertainty=None,
            uncertainty_status=QualityStatus.MISSING,
            uncertainty_note=None,
            missing_exactly=None,
            derivable=None,
            candidate_source=None,
            justified_approximation=None,
            impact=None,
            required_for=None,
            source_key_override=None,
        ):
            sk = source_key_override or source_key
            prov = self._prov_for(
                sk,
                target=target,
                method=method,
                depends_on=depends_on,
                notes=quality_note,
            )
            return ParameterRecord(
                name=f"{target}.{name}",
                value=value,
                unit=unit,
                status=status,
                source_key=sk,
                provenance=prov,
                target=target,
                category="atomic",
                uncertainty=uncertainty,
                uncertainty_unit=unit if uncertainty is not None else None,
                uncertainty_status=uncertainty_status,
                uncertainty_note=uncertainty_note,
                method=method,
                depends_on=list(depends_on or []),
                quality_note=quality_note,
                required_for=list(required_for or []),
                missing_exactly=missing_exactly,
                derivable=derivable,
                candidate_source=candidate_source,
                justified_approximation=justified_approximation,
                impact=impact,
            )

        quantities = {
            "wavelength_vac_nm": q(
                "wavelength_vac_nm",
                wvac,
                "nm",
                QualityStatus.VERIFIED,
                method="NIST Ritz wavenumber field converted: lambda_vac[nm] = 0.1/|ritz_wn[A^-1]|; "
                "cross-checked against NIST Ei/Ek energy difference",
                depends_on=["nist_ritz_wn_A_field_raw", "Ei", "Ek"],
                quality_note="NIST Ritz vacuum wavelength (not observed wavelength; obs_wl(A) field empty). "
                f"Energy-derived wavelength={row['wavelength_vac_nm_from_energy_cm']:.12f} nm; "
                f"relative difference={row['energy_wavelength_relative_difference']:.3e}",
                uncertainty=wunc,
                uncertainty_status=QualityStatus.DERIVED,
                uncertainty_note="Propagated from NIST unc_ritz_wn field; ExoData derived table agrees",
            ),
            "wavelength_air_nm": q(
                "wavelength_air_nm",
                wair,
                "nm",
                QualityStatus.DERIVED,
                method="Edlen (1966) standard-air formula vacuum_to_air (same formula as ExoData airvac.py); "
                "air wavelength is I/O representation only, never used for photon energy",
                depends_on=["wavelength_vac_nm"],
                quality_note="DERIVED air wavelength; cross-checked against ExoData derived table 999",
                source_key_override=SOURCE_KEYS["nist_lines"],
            ),
            "wavelength_unc_nm": q(
                "wavelength_unc_nm",
                wunc,
                "nm",
                QualityStatus.DERIVED,
                method="delta lambda[nm] = 0.1 * |unc_ritz_wn| / |ritz_wn|^2 from NIST Ritz wavenumber uncertainty",
                depends_on=["nist_unc_ritz_wn_A_field_raw", "nist_ritz_wn_A_field_raw"],
                quality_note="Wavelength uncertainty propagated from NIST Ritz wavenumber uncertainty; "
                "matches ExoData derived table to rounding",
            ),
            "photon_energy_cm": q(
                "photon_energy_cm",
                delta_cm,
                "cm^-1",
                QualityStatus.VERIFIED,
                method="Ek - Ei from NIST energy levels",
                depends_on=["Ei(cm-1)", "Ek(cm-1)"],
                quality_note="NIST energy difference; vacuum photon energy",
            ),
            "photon_energy_J": q(
                "photon_energy_J",
                energy_j,
                "J",
                QualityStatus.DERIVED,
                method="E[J] = h*c*100*DeltaE[cm^-1] with CODATA 2022 constants",
                depends_on=["photon_energy_cm"],
                quality_note="Derived photon energy; ExoData derived table value 1.83e-19 J is rounded",
            ),
            "frequency_Hz": q(
                "frequency_Hz",
                freq,
                "Hz",
                QualityStatus.DERIVED,
                method="nu[Hz] = c*100*DeltaE[cm^-1]",
                depends_on=["photon_energy_cm"],
            ),
            "A_ul_s": q(
                "A_ul_s",
                A,
                "s^-1",
                QualityStatus.VERIFIED,
                quality_note="NIST ASD Aki (spontaneous emission Einstein A_ul); accuracy code AAA; "
                "no quantitative uncertainty column returned by NIST",
                uncertainty=None,
                uncertainty_status=QualityStatus.MISSING,
                uncertainty_note="GAP-AT-02: qualitative accuracy AAA only; no numerical uncertainty",
            ),
            "A_ul_unc_s": q(
                "A_ul_unc_s",
                None,
                "s^-1",
                QualityStatus.MISSING,
                missing_exactly="Quantitative uncertainty of NIST Einstein A_ul; NIST lines CSV returned only qualitative accuracy code AAA",
                required_for=["M2/M7 radiative uncertainty budget"],
                candidate_source="NIST ASD uncertainty documentation or primary transition-probability evaluation; not acquired",
                justified_approximation="None numerically; accuracy code AAA retained; sensitivity study using declared bound only",
                impact="Cannot rigorously propagate A/f uncertainty into line strengths or synthesis",
            ),
            "f_lu": q(
                "f_lu",
                f,
                "dimensionless",
                QualityStatus.VERIFIED,
                quality_note="NIST ASD absorption oscillator strength fik for lower->upper; accuracy AAA; "
                "no quantitative uncertainty column returned by NIST",
                uncertainty=None,
                uncertainty_status=QualityStatus.MISSING,
                uncertainty_note="GAP-AT-02: no numerical uncertainty",
            ),
            "f_lu_unc": q(
                "f_lu_unc",
                None,
                "dimensionless",
                QualityStatus.MISSING,
                missing_exactly="Quantitative uncertainty of NIST absorption oscillator strength f_lu; accuracy code AAA only",
                required_for=["M2/M7 radiative uncertainty budget"],
                candidate_source="NIST ASD uncertainty documentation or primary evaluation; not acquired",
                justified_approximation="None numerically; accuracy code AAA retained",
                impact="Cannot rigorously propagate f uncertainty; A-from-f consistency is only a rounding check",
            ),
            "f_ul_signed": q(
                "f_ul_signed",
                f_ul_signed,
                "dimensionless",
                QualityStatus.DERIVED,
                method="Emission oscillator strength f_ul = -(g_l/g_u) f_lu (negative sign convention); "
                "g_l=2J_l+1, g_u=2J_u+1",
                depends_on=["f_lu", "g_lower", "g_upper"],
            ),
            "B_ul_SI": q(
                "B_ul_SI",
                B_ul,
                "m^3 J^-1 s^-2",
                QualityStatus.DERIVED,
                method="B_ul = A_ul c^3 / (8 pi h nu^3) in SI per-Hz energy-density convention",
                depends_on=["A_ul_s", "frequency_Hz"],
                quality_note="Derived Einstein stimulated-emission coefficient; units m^3 J^-1 s^-2 for per-Hz energy density",
            ),
            "B_lu_SI": q(
                "B_lu_SI",
                B_lu,
                "m^3 J^-1 s^-2",
                QualityStatus.DERIVED,
                method="B_lu = (g_u/g_l) B_ul",
                depends_on=["B_ul_SI", "g_lower", "g_upper"],
            ),
            "reduced_dipole_C_m": q(
                "reduced_dipole_C_m",
                d,
                "C m",
                QualityStatus.DERIVED,
                method="|<u||d||l>| = sqrt(3 pi eps0 hbar c^3 g_u A_ul / omega^3) from A_ul; "
                "validated against EQ-022 A-from-f relation",
                depends_on=["A_ul_s", "frequency_Hz", "g_upper"],
                quality_note="Reduced electric-dipole matrix element magnitude; phase convention deferred to M4/EQ-023",
            ),
            "line_strength_au": q(
                "line_strength_au",
                line_strength_au,
                "dimensionless",
                QualityStatus.DERIVED,
                method="S_au = |<u||d||l>|^2/(e a0)^2 = g_l f_lu / [(2/3) DeltaE_au] (same value); "
                "a0 derived from CODATA constants",
                depends_on=["reduced_dipole_C_m", "f_lu", "photon_energy_cm"],
                quality_note="Standard reduced line strength in atomic units. Note: ExoData DB column s_au "
                "for these rows equals 3*f_lu and uses a different definition; not used here.",
            ),
            "g_lower": q(
                "g_lower",
                gl,
                "dimensionless",
                QualityStatus.VERIFIED,
                quality_note="NIST g_i = 2J_lower+1; equals lower level g_stat",
                source_key_override=SOURCE_KEYS["nist_lines"],
            ),
            "g_upper": q(
                "g_upper",
                gu,
                "dimensionless",
                QualityStatus.VERIFIED,
                quality_note="NIST g_k = 2J_upper+1; equals upper level g_stat",
                source_key_override=SOURCE_KEYS["nist_lines"],
            ),
            "delta_g": q(
                "delta_g",
                delta_g,
                "dimensionless",
                QualityStatus.DERIVED,
                method="delta_g = g_u - g_l from LS-coupling estimates; inherits GAP-AT-01",
                depends_on=["lande_g_upper", "lande_g_lower"],
                quality_note="Derived magnetic sensitivity delta_g; not an independent measurement",
            ),
        }
        # Wave energy relation for air: ensure never used for energy
        sel = evaluate_e1_selection_rules(ll, ul)
        magnetic_components = build_magnetic_components(ll, ul)
        source_values = {
            "nist_cleaned_fields": row["cleaned_fields"],
            "nist_raw_fields": row["raw_fields"],
            "nist_ritz_wn_A_field": row["nist_ritz_wn_A_field_raw"],
            "nist_unc_ritz_wn_A_field": row["nist_unc_ritz_wn_A_field_raw"],
            "nist_observed_wavelength_field": row["observed_wavelength_field_raw"],
            "energy_derived_wavelength_vac_nm": row["wavelength_vac_nm_from_energy_cm"],
            "A_from_f_Eq022_s": A_from_f,
            "A_from_f_over_A": A_from_f / A,
            "exodata_derived_table_row": derived,
            "exodata_verified_table_row": verified,
        }
        quality_note = (
            f"NIST row: lower={row['lower_config_raw']} {row['lower_term_raw']} J={row['lower_J_text']}, "
            f"upper={row['upper_config_raw']} {row['upper_term_raw']} J={row['upper_J_text']}; "
            f"wavelength={row['wavelength_kind']} (observed field empty); "
            f"accuracy={row['accuracy_code']}; tp_ref={row['tp_ref']}; line_ref={row['line_ref']}. "
            "Air wavelength derived with Edlen 1966; photon energy from vacuum/energy difference."
        )
        return AtomicTransition(
            transition_id=transition_id,
            species="He I",
            lower_level_id=ll.level_id,
            upper_level_id=ul.level_id,
            multiplet="He I 10830 triplet (2^3S1 -> 2^3P0,1,2)",
            wavelength_kind="ritz",
            wavelength_origin="NIST Ritz wavenumber field (obs_wl empty); cross-checked with NIST Ei/Ek",
            observed_wavelength_nm=row["observed_wavelength_nm"],
            ritz_wavelength_nm=wvac,
            air_vacuum_method="Edlen (1966) standard-air dispersion; vacuum wavelength authoritative for photon energy",
            accuracy_code=row["accuracy_code"],
            tp_ref=row["tp_ref"],
            line_ref=row["line_ref"],
            quantities=quantities,
            selection_rules=sel,
            magnetic_components=magnetic_components,
            source_values=source_values,
            source_keys=[
                SOURCE_KEYS["nist_lines"],
                SOURCE_KEYS["nist_levels"],
                SOURCE_KEYS["derived_999"],
                SOURCE_KEYS["derived_997"],
            ],
            model_scope="baseline_M2-A",
            quality_note=quality_note,
            conflicts=[],
        )

    def _crosscheck_transition(
        self, tr: AtomicTransition, derived: dict, verified: dict
    ) -> None:
        """Record derived-table cross-checks; flag any real conflict explicitly."""
        checks = []
        pairs = [
            (
                "wavelength_vac_nm",
                tr.wavelength_vac_nm,
                derived.get("wavelength_vac_nm_num"),
                1e-6,
            ),
            (
                "wavelength_air_nm",
                tr.wavelength_air_nm,
                derived.get("wavelength_air_nm_num"),
                1e-6,
            ),
            (
                "wavelength_unc_nm",
                tr.wavelength_unc_nm,
                derived.get("wavelength_unc_nm_num"),
                1e-4,
            ),
            ("A_ul_s", tr.A_ul_s, derived.get("A_ki_s-1_num"), 1e-9),
            ("f_lu", tr.f_lu, derived.get("f_ik_num"), 1e-9),
            ("g_lower", tr.g_lower, derived.get("g_lower_num"), 1e-12),
            ("g_upper", tr.g_upper, derived.get("g_upper_num"), 1e-12),
        ]
        for name, a, b, tol in pairs:
            if b is None:
                checks.append(
                    {"quantity": name, "derived_999": None, "consistent": None}
                )
                continue
            rel = abs(a - b) / max(abs(b), 1e-300)
            ok = rel <= tol
            checks.append(
                {
                    "quantity": name,
                    "value": a,
                    "derived_999": b,
                    "relative_difference": rel,
                    "tolerance": tol,
                    "consistent": ok,
                }
            )
            if not ok:
                tr.conflicts.append(
                    {
                        "field": name,
                        "primary": a,
                        "alternative": b,
                        "alternative_source": "ExoData derived table 999",
                    }
                )
                # mark quantity conflicting without overwriting value
                q = tr.quantities[name]
                q.conflicts.append({"value": b, "source": "ExoData derived table 999"})
                q.status = QualityStatus.CONFLICTING
                self.registry.recorded_issues.append(
                    ValidationIssue(
                        "CONFLICTING_VALUE",
                        "error",
                        f"{tr.transition_id} {name}: NIST={a} conflicts with ExoData derived table={b}",
                        "transition",
                        tr.transition_id,
                    )
                )
        # Verified table cross-check for A/f/wavelengths if present
        if verified:
            for name, a, key, tol in [
                ("A_ul_s", tr.A_ul_s, "A_ki_s-1", 1e-9),
                ("f_lu", tr.f_lu, "f_ik", 1e-9),
            ]:
                try:
                    b = float(verified.get(key))
                except (TypeError, ValueError):
                    continue
                rel = abs(a - b) / max(abs(b), 1e-300)
                checks.append(
                    {
                        "quantity": name,
                        "value": a,
                        "derived_997": b,
                        "relative_difference": rel,
                        "tolerance": tol,
                        "consistent": rel <= tol,
                    }
                )
        tr.source_values["cross_checks"] = checks

    # ----------------------------------------------------- extended model
    def _build_extended_benchmark_lines(self, hazel_atom: dict) -> dict[str, dict]:
        """Assemble HAZEL term-level extended lines as APPROXIMATED benchmark data.

        Kept separate from the validated baseline transition registry because
        HAZEL's lines are term-level and their A/f values are not NIST-verified.
        """
        from .units import air_to_vacuum_nm

        out: dict[str, dict] = {}
        source_key = SOURCE_KEYS["hazel_atom"]
        for line in hazel_atom["transitions"]:
            label = line["line_label"]
            if label == "10830":
                continue
            key = f"HeI_ext_{label}_benchmark"
            wl_air = float(line["wavelength_nm"])
            wl_vac = float(air_to_vacuum_nm(wl_air))
            prov = self._prov_for(
                source_key,
                target=key,
                method="HAZEL 2.0 hardcoded transition line; air wavelength converted to vacuum via Edlen 1966",
                notes="Benchmark-only HAZEL value; not NIST-verified; GAP-AT-03",
            )
            out[key] = {
                "line_id": key,
                "label": label,
                "transition_role": line["transition_role"],
                "lower_term": line["lower_term_label"],
                "upper_term": line["upper_term_label"],
                "wavelength_air_nm": {
                    "value": wl_air,
                    "unit": "nm",
                    "status": QualityStatus.APPROXIMATED.value,
                    "source_key": source_key,
                    "provenance": prov,
                    "quality_note": "HAZEL hardcoded wavelength_A/10 (air); benchmark only",
                },
                "wavelength_vac_nm": {
                    "value": wl_vac,
                    "unit": "nm",
                    "status": QualityStatus.APPROXIMATED.value,
                    "source_key": source_key,
                    "provenance": prov,
                    "method": "Edlen 1966 air_to_vacuum_nm of HAZEL air wavelength",
                },
                "A_ul_s": {
                    "value": float(line["A_ul_s"]),
                    "unit": "s^-1",
                    "status": QualityStatus.APPROXIMATED.value,
                    "source_key": source_key,
                    "provenance": prov,
                    "quality_note": "HAZEL hardcoded A, 3 significant figures; not NIST-verified; benchmark only",
                },
                "f_lu": {
                    "value": None,
                    "unit": "dimensionless",
                    "status": QualityStatus.MISSING.value,
                    "source_key": SOURCE_KEYS["requirements"],
                    "provenance": self._prov_for(
                        SOURCE_KEYS["requirements"], target=key
                    ),
                    "quality_note": "NIST-verified A/f for 3^3 terms not acquired (GAP-AT-03); HAZEL line extra columns are not NIST f values",
                },
                "nist_transition_A_f_status": "MISSING (GAP-AT-03); benchmark-only HAZEL A; NIST 3^3 level energies verified separately",
                "raw_parameters": line["raw_parameters"],
            }
        return out

    def _pick_term_level(
        self, key: tuple[str, str], prefer_J: float
    ) -> AtomicLevel | None:
        candidates = [
            lv
            for lv in self.registry.levels.values()
            if (lv.configuration, lv.term) == key
        ]
        if not candidates:
            return None
        for lv in candidates:
            if abs(lv.J - prefer_J) < 1e-9:
                return lv
        return sorted(candidates, key=lambda x: x.J)[0]

    # -------------------------------------------------- collisions/missing
    def _build_collision_and_missing(
        self, rows: list[dict], notes_text: str, regimes: dict
    ) -> None:
        reg = self.registry
        source = SOURCE_KEYS["collisions"]
        source_key = source

        def make_prov(
            source_key_use, target, method=None, depends_on=None, notes=None, extra=None
        ):
            return self._prov_for(
                source_key_use,
                target=target,
                method=method,
                depends_on=depends_on,
                notes=notes,
                extra=extra,
            )

        def add_param(
            name,
            value,
            unit,
            status,
            *,
            target=None,
            category="collision",
            method=None,
            depends_on=None,
            quality_note=None,
            required_for=None,
            uncertainty=None,
            uncertainty_note=None,
            missing_exactly=None,
            derivable=None,
            candidate_source=None,
            justified_approximation=None,
            impact=None,
            source_key_use=source,
            provenance_extra=None,
        ):
            p = ParameterRecord(
                name=name,
                value=value,
                unit=unit,
                status=status,
                source_key=source_key_use,
                provenance=make_prov(
                    source_key_use,
                    target or name,
                    method=method,
                    depends_on=depends_on,
                    notes=quality_note,
                    extra=provenance_extra,
                ),
                target=target or name,
                category=category,
                uncertainty=uncertainty,
                uncertainty_unit=unit if uncertainty is not None else None,
                uncertainty_status=QualityStatus.MISSING,
                uncertainty_note=uncertainty_note,
                method=method,
                depends_on=list(depends_on or []),
                quality_note=quality_note,
                required_for=list(required_for or []),
                missing_exactly=missing_exactly,
                derivable=derivable,
                candidate_source=candidate_source,
                justified_approximation=justified_approximation,
                impact=impact,
            )
            reg.add_parameter(p)
            return p

        # Direct rows from ExoData collision table
        row_by_index = {i + 1: row for i, row in enumerate(rows)}
        if len(rows) < 12:
            raise ValueError("Unexpected collision table row count")
        # Row 1: q13a
        r = row_by_index[1]
        add_param(
            "COL_e_He2S3_to_2S1_q13a",
            r["value"],
            r["unit"],
            QualityStatus.VERIFIED,
            target="e- + He(2^3S) -> e- + He(2^1S) singlet-triplet excitation q_13a",
            method="Quoted thermal value from Oklopcic & Hirata 2018 Sec. 3.3 (Bray et al. 2000 collision strengths); "
            "value as evaluated in OH18",
            quality_note="Published value quoted in acquired OH18 TeX; temperature condition: "
            + r.get("temperature_or_energy", "")
            + "; uncertainty not reported",
            required_for=["M5 collision interface", "2^3S/2^1S population balance"],
            uncertainty_note="No uncertainty reported in source",
            provenance_extra={
                "original_source_field": r.get("source"),
                "equation_or_context": r.get("equation_or_context"),
                "temperature_or_energy": r.get("temperature_or_energy"),
            },
        )
        for idx, name, target in [
            (2, "COL_e_He2S1_to_2S3_q31a", "e- + He(2^1S) -> e- + He(2^3S) q_31a"),
            (
                3,
                "COL_e_He2S1_to_2S3_q31b",
                "e- + He(2^1S) -> e- + He(2^3S) q_31b (second channel)",
            ),
        ]:
            r = row_by_index[idx]
            add_param(
                name,
                r["value"],
                r["unit"],
                QualityStatus.VERIFIED,
                target=target,
                method="Quoted thermal value from Oklopcic & Hirata 2018 Sec. 3.3 (Bray et al. 2000)",
                quality_note="Published value quoted in acquired OH18 TeX; uncertainty not reported",
                required_for=["M5 collision interface", "2^3S/2^1S population balance"],
                uncertainty_note="No uncertainty reported in source",
                provenance_extra={
                    "original_source_field": r.get("source"),
                    "equation_or_context": r.get("equation_or_context"),
                    "temperature_or_energy": r.get("temperature_or_energy"),
                },
            )
        r = row_by_index[4]
        add_param(
            "COL_He2S3_H_Penning_ionization_Q31",
            r["value"],
            r["unit"],
            QualityStatus.APPROXIMATED,
            target="He(2^3S) + H -> HeH+ + e / He + H+ + e ionization Q_31",
            method="Published approximate rate ~5e-10 cm^3 s^-1 for T~10^4 K from OH18 citing Roberge & Dalgarno 1982",
            quality_note="Paper uses '~' approximate value; factor-level uncertainty; T~10^4 K regime",
            required_for=[
                "M5 collision/ionization interface",
                "metastable population loss",
            ],
            uncertainty_note="Approximate (~) value; no numerical uncertainty",
            provenance_extra={
                "original_source_field": r.get("source"),
                "temperature_or_energy": r.get("temperature_or_energy"),
            },
        )
        r = row_by_index[5]
        add_param(
            "COL_He2S3_M1_decay_A31",
            r["value"],
            r["unit"],
            QualityStatus.VERIFIED,
            target="He(2^3S) -> He(1^1S) radiative magnetic-dipole decay A_31",
            category="radiative",
            method="Quoted in OH18 Sec. 3.3 citing Drake (1971); A_31=1.272e-4 s^-1",
            quality_note="Radiative M1 decay (not collisional); lifetime ~2.2 hr; primary Drake 1971 not independently re-derived",
            required_for=["M5/M4 metastable lower-level loss balance"],
            uncertainty_note="No uncertainty reported in acquired source",
            provenance_extra={"original_source_field": r.get("source")},
        )
        r = row_by_index[6]
        add_param(
            "COL_e_He2S3_spin_exchange_sigma",
            r["value"],
            r["unit"],
            QualityStatus.APPROXIMATED,
            target="e- elastic spin-exchange depolarization cross section of He(2^3S)",
            method="Published order-of-magnitude estimate sigma ~100 A^2 ~1e-14 cm^2 at E~0.5 eV from Oklopcic et al. 2020 Appendix",
            quality_note="Order-of-magnitude (paper uses '~'); not rank-resolved; attribution corrected to "
            "Sklarew & Callaway (1968), Phys. Rev. 175, 103, DOI 10.1103/PhysRev.175.103 "
            "(ExoData row text says 'Sklarew & Dahler 1968'; original ExoData not modified).",
            required_for=[
                "M5 depolarizing collision interface",
                "order-of-magnitude density threshold",
            ],
            uncertainty_note="Order-of-magnitude only",
            provenance_extra={
                "original_source_field": r.get("source"),
                "citation_correction": "Sklarew & Callaway (1968), Phys. Rev. 175, 103, DOI 10.1103/PhysRev.175.103 (not 'Sklarew & Dahler')",
                "temperature_or_energy": r.get("temperature_or_energy"),
            },
        )
        r = row_by_index[7]
        add_param(
            "COL_e_He2S3_spin_exchange_rate_R",
            r["value"],
            r["unit"],
            QualityStatus.DERIVED,
            target="e- elastic spin-exchange depolarization rate coefficient R",
            method="R = sigma * sqrt(2E/m_e) evaluated at E~0.5 eV from the approximate sigma; derived in O20 Appendix",
            quality_note="Order-of-magnitude derived rate; NOT rank-resolved; inherits approximate sigma; "
            "depends on COL_e_He2S3_spin_exchange_sigma",
            required_for=[
                "M5 depolarizing collision interface",
                "depolarization threshold estimate",
            ],
            uncertainty_note="Order-of-magnitude; inherited from approximate sigma",
            depends_on=["COL_e_He2S3_spin_exchange_sigma"],
            provenance_extra={
                "original_source_field": r.get("source"),
                "temperature_or_energy": r.get("temperature_or_energy"),
            },
        )
        r = row_by_index[8]
        add_param(
            "COL_e_He2S3_to_2P3_excitation_rate",
            r["value"],
            r["unit"],
            QualityStatus.APPROXIMATED,
            target="e- collisional excitation 2^3S -> 2^3P resonance rate coefficient",
            method="Published order-of-magnitude ~1e-7 cm^3 s^-1 (O20 Appendix, citing Bray et al. 2000)",
            quality_note="Order-of-magnitude ('~'); not used quantitatively in O20 lower-level balance; not rank/M-resolved",
            required_for=[
                "M5 collision interface",
                "upper-level collisional excitation",
            ],
            uncertainty_note="Order-of-magnitude only",
            provenance_extra={
                "original_source_field": r.get("source"),
                "temperature_or_energy": r.get("temperature_or_energy"),
            },
        )
        r = row_by_index[9]
        add_param(
            "COL_He2S3_H_spin_exchange_rate",
            r["value"],
            r["unit"],
            QualityStatus.MISSING,
            target="He(2^3S) + H elastic spin-exchange depolarization rate coefficient",
            category="depolarization",
            missing_exactly="Published He(2^3S)+H elastic spin-exchange depolarization rate coefficient; "
            "Oklopcic et al. 2020 Appendix explicitly states no published rate coefficient was found "
            "(only an estimated cross-section ~1e-15 cm^2, not a rate)",
            required_for=[
                "M5 collision interface",
                "Hanle depolarization in neutral-dominated atmosphere",
            ],
            derivable="Not derivable from existing data: only a cross-section estimate without a stated relative-velocity "
            "distribution or energy-resolved/rank-resolved data; requires quantum collision calculation or publication",
            candidate_source="Oklopcic et al. 2020 Appendix (arXiv:1910.02504) explicitly states no published rate; "
            "new He(2^3S)+H spin-exchange calculation/literature needed",
            justified_approximation="None numerically. O20 notes it may be negligible vs electrons unless ionization fraction <~0.0025, "
            "but no rate value is inserted into the model.",
            impact="Neutral-dominated upper-atmosphere depolarization unknown; baseline collision-free only; "
            "quantitative high-density/neutral-regime predictions blocked.",
            provenance_extra={
                "original_source_field": r.get("source"),
                "row_status": r.get("status"),
            },
        )
        r = row_by_index[10]
        add_param(
            "COL_photoionization_He2S3_2P3_cross_section_table",
            r["value"],
            r["unit"],
            QualityStatus.MISSING,
            target="He(2^3S)/He(2^3P) photoionization cross-section table",
            category="photoionization",
            missing_exactly="Numerical wavelength/energy-dependent photoionization cross-section table for He(2^3S) and He(2^3P); "
            "threshold ~4.8 eV (~260 nm) is stated only as context; the Norcross 1971 numerical table is not acquired",
            required_for=[
                "M5 ionization interface",
                "absolute metastable population balance",
            ],
            derivable="No from existing local data; threshold alone is not a cross-section function; requires acquisition "
            "of Norcross 1971 table or atomic photoionization calculation",
            candidate_source="Norcross 1971 (identified in requirements-specification reference registry as REF-012); numerical table not acquired",
            justified_approximation="None; photoionization is omitted and the baseline does not determine absolute metastable population",
            impact="Absolute 2^3S/2^3P number densities and photoionization loss rates cannot be computed in the atomic engine; "
            "requires external atmosphere/ionization model or acquired cross-section table.",
            provenance_extra={
                "original_source_field": r.get("source"),
                "row_status": r.get("status"),
            },
        )
        r = row_by_index[11]
        add_param(
            "COL_radiative_recombination_He_to_2S3_2P3_table",
            r["value"],
            r["unit"],
            QualityStatus.MISSING,
            target="Radiative recombination coefficients to He(2^3S) and He(2^3P)",
            category="recombination",
            missing_exactly="Temperature-dependent case-B radiative recombination coefficients to He(2^3S)/He(2^3P) and branching; "
            "only a footnote quoting ~75% of recombinations to triplet is present, not a numerical table",
            required_for=[
                "M5 recombination interface",
                "absolute metastable population balance",
            ],
            derivable="No from existing local data; requires Osterbrock & Ferland table or atomic calculation",
            candidate_source="Osterbrock & Ferland (referenced in OH18 Sec. 3.3); numerical table not acquired",
            justified_approximation="None; the ~75% triplet footnote is insufficient for quantitative state-resolved recombination",
            impact="Absolute 2^3S/2^3P populations not determined by atomic engine alone; baseline omits recombination.",
            provenance_extra={"original_source_field": r.get("source")},
        )
        r = row_by_index[12]
        add_param(
            "COL_electron_density_threshold_depolarization_0.05au",
            r["value"],
            r["unit"],
            QualityStatus.APPROXIMATED,
            target="Threshold electron density for depolarizing collisions to compete with 10830 scattering at 0.05 au (Sun-like)",
            category="depolarization",
            method="n_e R > 3 A_ul fbar_1083 = 3e3 s^-1 using fbar_1083=1e-4 and R~7e-7 cm^3 s^-1 => n_e > 4e9 cm^-3",
            quality_note="Published derived order-of-magnitude threshold (O20 Appendix); assumes fbar=1e-4, R~7e-7, 0.05 au Sun-like; "
            "not a universal threshold and inherits approximate R",
            required_for=["collision regime assessment"],
            uncertainty_note="Order-of-magnitude threshold; sensitivity to fbar, R, orbital distance",
            depends_on=[
                "COL_e_He2S3_spin_exchange_rate_R",
                "CODATA/OH18 pumping scale",
            ],
            provenance_extra={
                "original_source_field": r.get("source"),
                "temperature_or_energy": r.get("temperature_or_energy"),
            },
        )

        # Missing entries from scientific requirementss not present as numeric rows
        missing_extra = [
            dict(
                name="COL_electron_impact_state_to_state_M_rates",
                unit="cm^3 s^-1",
                category="collision",
                target="Electron-impact inelastic state-to-state / M-resolved rates for He 2^3S/2^3P",
                missing_exactly="Electron-impact inelastic state-to-state and magnetic-sublevel (M-resolved) rates for He 2^3S and 2^3P "
                "(REQ-COL-004); only term-level singlet-triplet and an order-of-magnitude 2^3S->2^3P rate exist",
                required_for=[
                    "M5 collision interface",
                    "M4 density-matrix collisional source terms",
                ],
                derivable="No; requires electron-collision cross sections resolved by levels/coherences and temperature",
                candidate_source="Electron-He collision calculations/publications (Bray et al. 2000 collision strengths; M-resolved data not acquired)",
                justified_approximation="None quantitative; collision-free baseline only (collision_model=none)",
                impact="Collisional excitation/de-excitation and alignment transfer cannot be modeled quantitatively.",
            ),
            dict(
                name="COL_rank_dependent_depolarization_2S3_2P3",
                unit="s^-1 or cm^3 s^-1",
                category="depolarization",
                target="Rank-dependent collisional depolarization rates for 2^3S (K=1,2) and 2^3P levels/coherences",
                missing_exactly="Rank-resolved (K=1,2 lower; upper levels/coherences) collisional depolarization rates for He 2^3S and 2^3P "
                "(REQ-COL-010); electron spin-exchange only order-of-magnitude and not rank-resolved; neutral H rate absent",
                required_for=[
                    "M5 collision interface",
                    "M4 SEE collisional relaxation",
                    "M6 Hanle depolarization",
                ],
                derivable="No; requires rank-resolved collisional cross sections/rate coefficients",
                candidate_source="Quantum collision calculations for He 2^3S/2^3P + e-/H; not acquired",
                justified_approximation="None quantitative; baseline collision_model=none; order-of-magnitude electron total rate may be used only explicitly flagged for rough bounds",
                impact="Cannot predict Hanle depolarization by collisions quantitatively; collision-free upper/lower polarization limits only.",
            ),
            dict(
                name="COL_collisional_alignment_transfer_matrix",
                unit="s^-1",
                category="collision",
                target="Collisional alignment/coherence transfer matrix between levels/ranks",
                missing_exactly="Collisional transfer/relaxation matrix coupling populations, orientation and alignment between He 2^3S/2^3P "
                "levels and coherences (REQ-COL-011)",
                required_for=["M5 collision interface", "M4 SEE collisional terms"],
                derivable="No; requires state-to-state / tensor-resolved collisional data",
                candidate_source="Quantum collision calculations; no table acquired",
                justified_approximation="None quantitative; omitted in baseline collision_model=none",
                impact="Inter-level collisional alignment transfer cannot be modeled; collision-free baseline only.",
            ),
            dict(
                name="COL_neutral_pressure_broadening_damping",
                unit="s^-1",
                category="collision",
                target="Neutral elastic collisions / pressure broadening and damping rates",
                missing_exactly="Neutral perturber elastic collision depolarization, pressure broadening/damping rates and line-shift coefficients "
                "for He I 10830 (REQ-COL-012)",
                required_for=["M5 collision interface", "M7 line profile damping"],
                derivable="No; requires He-H/He-He/He-neutral broadening data at relevant temperatures",
                candidate_source="Neutral broadening literature/tables; not acquired",
                justified_approximation="None; natural radiative width only in atomic model; no pressure damping inserted",
                impact="Line damping/profiles in dense neutral atmospheres unsupported quantitatively; Hanle lower-level depolarization by neutrals unknown.",
            ),
            dict(
                name="COL_other_ionization_excitation_cascade_rates",
                unit="cm^3 s^-1",
                category="collision",
                target="Other collisional ionization/excitation/cascade rates",
                missing_exactly="Additional collisional ionization, excitation, de-excitation and cascade rates for He 2^3S/2^3P and neighbouring states "
                "(REQ-COL-016)",
                required_for=[
                    "M5 collision interface",
                    "multi-level population balance",
                ],
                derivable="No; requires collisional rate tables",
                candidate_source="Atomic collision databases/publications; not acquired",
                justified_approximation="None quantitative; omitted in baseline collision_model=none",
                impact="Cascade and ionization pathways beyond sparse tabulated values cannot be quantified.",
            ),
            dict(
                name="AT_measured_lande_g_HeI_2S3_2P3",
                unit="dimensionless",
                category="atomic",
                target="Measured He I 2^3S/2^3P Landé g-factors",
                missing_exactly="Measured Landé g-factors and uncertainties for He I 2^3S1 and 2^3P0,1,2 (GAP-AT-01); NIST ASD level query reports no Landé factors for He I",
                required_for=[
                    "M2 magnetic Hamiltonian",
                    "M6 Hanle/Zeeman",
                    "M7 synthesis",
                ],
                derivable="LS-coupling estimates derived: g=2.0 lower; g=0.0,1.5,1.5 upper; NOT measured; configuration mixing may shift ~0.1% or more",
                candidate_source="NIST ASD Landé g compilation / experimental Zeeman data; none returned locally",
                justified_approximation="LS-coupling g_L=1, g_S=2 baseline (scientific requirements), flagged DERIVED; alternative g_S=2.002319 changes g by ~0.12%",
                impact="Magnetic sensitivities/Hanle critical fields inherit LS-coupling estimate; uncertainty not quantified.",
            ),
            dict(
                name="AT_HeI_10830_A_uncertainty",
                unit="s^-1",
                category="atomic",
                target="Quantitative uncertainty of NIST Einstein A_ul (10830 triplet)",
                missing_exactly="Numerical uncertainty of NIST Aki for the three 10830 components (GAP-AT-02); only qualitative accuracy code AAA returned",
                required_for=["M2/M7 radiative uncertainty budget"],
                derivable="No from returned CSV; requires NIST uncertainty documentation or primary evaluation",
                candidate_source="NIST ASD documentation/primary transition-probability evaluation; not acquired",
                justified_approximation="None numeric; qualitative AAA retained; sensitivity study only",
                impact="Cannot rigorously propagate A uncertainty into line strength/synthesis; A-from-f consistency is not a substitute.",
            ),
            dict(
                name="AT_HeI_10830_f_uncertainty",
                unit="dimensionless",
                category="atomic",
                target="Quantitative uncertainty of NIST absorption oscillator strength f_lu (10830 triplet)",
                missing_exactly="Numerical uncertainty of NIST fik for the three 10830 components (GAP-AT-02); only qualitative accuracy code AAA returned",
                required_for=["M2/M7 radiative uncertainty budget"],
                derivable="No from returned CSV; requires NIST documentation/primary evaluation",
                candidate_source="NIST ASD documentation/primary evaluation; not acquired",
                justified_approximation="None numeric; qualitative AAA retained",
                impact="Cannot rigorously propagate f uncertainty; only rounding-level A-from-f consistency verified.",
            ),
            dict(
                name="AT_HeI_extended_3S3_3P3_3D3_NIST_A_f",
                unit="mixed",
                category="atomic",
                target="NIST-verified transition probabilities/oscillator strengths for 3888/7065/5876 A extended terms",
                missing_exactly="NIST-verified A/f and line data for transitions involving 3^3S, 3^3P, 3^3D (3888/7065/5876 A; GAP-AT-03). "
                "NIST level energies for these terms ARE present/verified in local DB, but transition lines were not acquired.",
                required_for=["M2-B extended five-term benchmark model"],
                derivable="NIST energies give wavelengths; A/f cannot be derived from energy levels alone; HAZEL hardcoded A values exist but are benchmark-only",
                candidate_source="NIST ASD lines query for He I 3^3S/3^3P/3^3D transitions; not acquired",
                justified_approximation="Use HAZEL 2.0 hardcoded A/wavelengths only in explicitly flagged M2-B benchmark mode; not baseline science",
                impact="Extended five-term model cannot be treated as NIST-verified; baseline M2-A unaffected.",
            ),
            dict(
                name="AT_HeI_10830_observed_wavelength",
                unit="nm",
                category="atomic",
                target="Observed (non-Ritz) wavelength of He I 10830 components",
                missing_exactly="Observed wavelength field obs_wl(A) returned empty by NIST lines query; only Ritz wavenumber/wavelength available",
                required_for=[
                    "optional comparison with observed air wavelengths; not required for Ritz-based photon energy"
                ],
                derivable="Ritz wavelength is present with NIST Ritz uncertainty and AAA accuracy; observed wavelength cannot be derived from Ritz",
                candidate_source="NIST ASD or laboratory wavelength measurement; not returned in local query",
                justified_approximation="Use NIST Ritz vacuum wavelength and Edlen air conversion; documented as Ritz, never mislabeled observed",
                impact="No direct observed wavelength value; not a blocker for atomic model because Ritz wavelength + uncertainty is available.",
            ),
        ]
        for item in missing_extra:
            add_param(
                item["name"],
                None,
                item["unit"],
                QualityStatus.MISSING,
                target=item["target"],
                category=item["category"],
                missing_exactly=item["missing_exactly"],
                required_for=item["required_for"],
                derivable=item["derivable"],
                candidate_source=item["candidate_source"],
                justified_approximation=item["justified_approximation"],
                impact=item["impact"],
                source_key_use=SOURCE_KEYS["requirements"],
            )

        # Store context notes in registry metadata (not parameters)
        reg.metadata["collision_depolarization_context"] = {
            "collision_model_baseline": "none",
            "collision_table_source": SOURCE_KEYS["collisions"],
            "collision_notes_file": COLLISION_NOTES_REL,
            "collision_notes_sha256": self.source_provenance[
                SOURCE_KEYS["collision_notes"]
            ].sha256,
            "citation_correction": "Derived ExoData collision notes cite 'Sklarew & Dahler 1968'; correct attribution is "
            "Sklarew & Callaway (1968), Phys. Rev. 175, 103, DOI 10.1103/PhysRev.175.103. "
            "ExoData was not modified.",
            "regimes_context": regimes,
            "missing_rate_policy": "No silent zeros: missing collision/photoionization/recombination rates fail unless "
            "an explicit approximation flag is selected; baseline records collision_model=none.",
        }

    # ------------------------------------------------------- derived values
    def _build_derived_quantities(self) -> dict:
        reg = self.registry
        baseline_trans = [
            tr for tr in reg.transitions.values() if tr.model_scope == "baseline_M2-A"
        ]
        baseline_levels = [
            lv for lv in reg.levels.values() if lv.model_scope == "baseline_M2-A"
        ]
        lower = [lv for lv in baseline_levels if lv.term == "2^3S"][0]
        uppers = sorted(
            [lv for lv in baseline_levels if lv.term == "2^3P"], key=lambda x: x.J
        )
        # A and lifetime per upper level
        lifetime_by_upper = {}
        branching = {}
        widths = {}
        for lv in uppers:
            trs = [tr for tr in baseline_trans if tr.upper_level_id == lv.level_id]
            A_total = sum(tr.A_ul_s for tr in trs)
            tau = 1.0 / A_total
            lifetime_by_upper[lv.level_id] = {
                "value": tau,
                "unit": "s",
                "status": QualityStatus.DERIVED.value,
                "method": "tau_u = 1 / sum_l A_ul; baseline two-term model has one decay channel to 2^3S1",
                "A_total_s_inv": A_total,
                "depends_on": [tr.transition_id + ".A_ul_s" for tr in trs],
                "uncertainty": None,
                "uncertainty_unit": "s",
                "uncertainty_status": QualityStatus.MISSING.value,
                "uncertainty_note": "A_ul quantitative uncertainty missing (GAP-AT-02)",
            }
            branching[lv.level_id] = {
                tr.lower_level_id: tr.A_ul_s / A_total for tr in trs
            }
            widths[lv.level_id] = {
                "natural_width_angular_s_inv": A_total,
                "natural_width_FWHM_Hz": A_total / (2.0 * math.pi),
                "natural_width_FWHM_MHz": A_total / (2.0 * math.pi) / 1e6,
                "natural_width_FWHM_km_s": (A_total / (2.0 * math.pi))
                * (trs[0].wavelength_vac_nm * 1e-9)
                / 1000.0,
                "status": QualityStatus.DERIVED.value,
                "uncertainty_status": QualityStatus.MISSING.value,
            }
        # Fine structure splittings from NIST energies
        by_J = {lv.J: lv for lv in uppers}
        fs = {}
        for j1, j2 in [(1.0, 0.0), (2.0, 1.0)]:
            diff_cm = by_J[j1].energy_cm - by_J[j2].energy_cm
            diff_hz = cm_to_hz(diff_cm)
            lam_cm = 1.0e7 / abs(by_J[j1].energy_cm - lower.energy_cm)
            fs[f"J{int(j1)}_minus_J{int(j2)}"] = {
                "value_cm": diff_cm,
                "value_GHz": diff_hz / 1e9,
                "value_km_s": (
                    diff_hz / (cm_to_hz(by_J[j1].energy_cm - lower.energy_cm))
                )
                * 299792.458,
                "status": QualityStatus.DERIVED.value,
                "method": "NIST level energy differences; km/s = c * Delta nu / nu_ul using J=%d lower 10830 line"
                % int(j1),
            }
        # Magnetic sensitivity summary
        magnetic = {
            "larmor_omega_rad_s_T": BOHR_MAGNETON.value / REDUCED_PLANCK_CONSTANT.value,
            "larmor_frequency_Hz_T": larmor_frequency_per_tesla(),
            "generated_by": "g_J*M_J weak-field sublevels; Landé g LS-coupling DERIVED (GAP-AT-01)",
            "transitions": {
                tr.transition_id: {
                    "delta_g": tr.quantities["delta_g"].value,
                    "delta_g_status": tr.quantities["delta_g"].status.value,
                    "n_magnetic_components": len(tr.magnetic_components),
                    "selection_rule": "q = M_u - M_l in {-1,0,+1}",
                }
                for tr in baseline_trans
            },
        }
        # A-from-f consistency summary
        consistency = {}
        for tr in baseline_trans:
            A_from_f = tr.source_values["A_from_f_Eq022_s"]
            consistency[tr.transition_id] = {
                "A_ul_s": tr.A_ul_s,
                "A_from_f_Eq022_s": A_from_f,
                "relative_difference": abs(A_from_f - tr.A_ul_s) / tr.A_ul_s,
                "status": QualityStatus.DERIVED.value,
            }
        # Tensor/coherence structure summary per baseline term
        coherence = self._build_coherence_structure()
        return {
            "upper_level_lifetimes": lifetime_by_upper,
            "branching_ratios": branching,
            "natural_widths": widths,
            "fine_structure_splittings": fs,
            "magnetic_sensitivity": magnetic,
            "A_from_f_consistency": consistency,
            "coherence_structure": coherence,
            "exodata_derived_regimes_context": self.registry.sources.get(
                SOURCE_KEYS["regimes"], {}
            ),
        }

    def _build_coherence_structure(self) -> dict:
        reg = self.registry
        out = {}
        for term_label in ("2^3S", "2^3P"):
            levels = sorted(
                [
                    lv
                    for lv in reg.levels.values()
                    if lv.model_scope == "baseline_M2-A" and lv.term == term_label
                ],
                key=lambda x: x.J,
            )
            pairs = []
            for i, a in enumerate(levels):
                for b in levels[i:]:
                    Ja, Jb = a.J, b.J
                    # K integer from |Ja-Jb| to Ja+Jb
                    kmin = int(round(abs(Ja - Jb)))
                    kmax = int(round(Ja + Jb))
                    components = []
                    for K in range(kmin, kmax + 1):
                        for Q in range(-K, K + 1):
                            components.append({"K": K, "Q": Q})
                    pairs.append(
                        {
                            "J_lower_index": Ja,
                            "J_upper_index": Jb,
                            "J_pair": [Ja, Jb],
                            "K_min": kmin,
                            "K_max": kmax,
                            "allowed_K": list(range(kmin, kmax + 1)),
                            "n_Q_components_all_K": len(components),
                            "components": components,
                        }
                    )
            out[term_label] = {
                "level_J_values": [lv.J for lv in levels],
                "pairs": pairs,
                "note": "Full term-resolved density matrix includes diagonal (J=J') and coherence (J<J') elements; "
                "lower J=1 has K=0,1,2 (9 real parameters); upper 2^3P J=2 supports K=0..4. "
                "This is model structure only; SEE solver not implemented in atomic model.",
            }
        return out

    def _build_term_metadata(self, scope: str) -> list[dict]:
        reg = self.registry
        levels = [lv for lv in reg.levels.values() if lv.model_scope == scope]
        terms: dict[str, list[AtomicLevel]] = {}
        for lv in levels:
            terms.setdefault(lv.term, []).append(lv)
        out = []
        for term_label in sorted(terms):
            lvs = sorted(terms[term_label], key=lambda x: x.J)
            first = lvs[0]
            terms_out = {
                "term": term_label,
                "configuration": first.configuration,
                "configuration_raw": first.configuration_raw,
                "term_raw": first.term_raw,
                "L": first.L,
                "S": first.S,
                "multiplicity": int(round(2 * first.S + 1)),
                "parity": first.parity,
                "level_ids": [lv.level_id for lv in lvs],
                "J_values": [lv.J for lv in lvs],
                "g_stat_values": [lv.g_stat for lv in lvs],
                "energies_cm": [lv.energy_cm for lv in lvs],
                "model_scope": scope,
            }
            out.append(terms_out)
        return out

    # ------------------------------------------------------ HAZEL compare
    def _build_hazel_comparison(
        self, hazel_atom: dict, hazel_io: dict, self_check: dict, terms_ext: list[dict]
    ) -> dict:
        reg = self.registry
        # Baseline NIST levels
        lvl_2s = self._find_level("1s.2s", "3S", 1.0)
        lvl_2p = {j: self._find_level("1s.2p", "3P*", j) for j in (0.0, 1.0, 2.0)}
        base_tr = sorted(
            [
                tr
                for tr in reg.transitions.values()
                if tr.model_scope == "baseline_M2-A"
            ],
            key=lambda t: t.transition_id,
        )
        # NIST 2^3P relative to J=0
        nist_rel_2p = {
            str(int(j)): lvl_2p[j].energy_cm - lvl_2p[0.0].energy_cm
            for j in (0.0, 1.0, 2.0)
        }
        hazel_terms = {t["hazel_term_index"]: t for t in hazel_atom["terms"]}
        hazel_2p = hazel_terms[2]
        hazel_rel_2p = {
            str(int(j)): float(e)
            for j, e in zip(hazel_2p["J_values"], hazel_2p["relative_energies_cm"])
        }
        diff_2p = {j: hazel_rel_2p[j] - nist_rel_2p[j] for j in nist_rel_2p}
        # 10830 line comparison: HAZEL line index 1
        hazel_10830 = [
            l for l in hazel_atom["transitions"] if l["line_label"] == "10830"
        ][0]
        # NIST combined line representative: use component J0? HAZEL has one term-level line;
        # compare A to NIST common A and wavelength to NIST J0->J0 air.
        nist_J0 = [tr for tr in base_tr if reg.get_level(tr.upper_level_id).J == 0.0][0]
        diffs_10830 = {
            "A_ul_hazel_s": hazel_10830["A_ul_s"],
            "A_ul_nist_s": nist_J0.A_ul_s,
            "A_relative_difference_hazel_minus_nist": (
                hazel_10830["A_ul_s"] - nist_J0.A_ul_s
            )
            / nist_J0.A_ul_s,
            "wavelength_air_nm_hazel": hazel_10830["wavelength_nm"],
            "wavelength_air_nm_nist_J0": nist_J0.wavelength_air_nm,
            "wavelength_air_difference_nm": hazel_10830["wavelength_nm"]
            - nist_J0.wavelength_air_nm,
            "wavelength_air_difference_angstrom": (
                hazel_10830["wavelength_nm"] - nist_J0.wavelength_air_nm
            )
            * 10.0,
            "wavelength_air_difference_relative": (
                hazel_10830["wavelength_nm"] - nist_J0.wavelength_air_nm
            )
            / nist_J0.wavelength_air_nm,
        }
        # Extended term splitting comparisons
        extended_comp = {}
        for term_label, hazel_idx in [("3^3P", 4), ("3^3D", 5)]:
            lvs = sorted(
                [
                    lv
                    for lv in reg.levels.values()
                    if lv.model_scope == "benchmark_M2-B_HAZEL"
                    and lv.term == term_label
                ],
                key=lambda x: x.J,
            )
            if not lvs:
                continue
            ht = hazel_terms[hazel_idx]
            ref_J = lvs[0].J
            nist_rel = {str(int(lv.J)): lv.energy_cm - lvs[0].energy_cm for lv in lvs}
            hazel_rel = {
                str(int(j)): float(e)
                for j, e in zip(ht["J_values"], ht["relative_energies_cm"])
            }
            extended_comp[term_label] = {
                "nist_J_values": [lv.J for lv in lvs],
                "hazel_J_values": ht["J_values"],
                "nist_relative_energies_cm": nist_rel,
                "hazel_relative_energies_cm": hazel_rel,
                "differences_hazel_minus_nist_cm": {
                    k: hazel_rel[k] - nist_rel[k] for k in nist_rel if k in hazel_rel
                },
                "note": "Relative splittings only; HAZEL has no absolute term energies.",
            }
        # Extended line wavelengths vs NIST level-derived air wavelengths (informational)
        extended_lines = []
        for line in hazel_atom["transitions"]:
            if line["line_label"] == "10830":
                continue
            info = {
                "line_label": line["line_label"],
                "transition_role": line["transition_role"],
                "hazel_A_ul_s": line["A_ul_s"],
                "hazel_wavelength_air_nm": line["wavelength_nm"],
                "nist_transition_A_f_status": "MISSING (GAP-AT-03); not acquired",
            }
            # compute NIST energy-derived vacuum/air wavelengths for all term level pairs
            low_label = line["lower_term_label"]
            up_label = line["upper_term_label"]
            # representative bright fine-structure pair using lowest-J allowed
            lows = sorted(
                [lv for lv in reg.levels.values() if lv.term == low_label],
                key=lambda x: x.J,
            )
            ups = sorted(
                [lv for lv in reg.levels.values() if lv.term == up_label],
                key=lambda x: x.J,
            )
            if lows and ups:
                # HAZEL term-level wavelength ignore fine structure; compare to g-weighted
                # centroid difference of the NIST term levels.
                def centroid(levels):
                    num = sum(lv.g_stat * lv.energy_cm for lv in levels)
                    den = sum(lv.g_stat for lv in levels)
                    return num / den

                delta = centroid(ups) - centroid(lows)
                wl_vac = 1.0e7 / delta
                wl_air = vacuum_to_air_nm(wl_vac)
                info["nist_term_centroid_wavelength_air_nm"] = wl_air
                info["difference_hazel_minus_nist_air_nm"] = (
                    line["wavelength_nm"] - wl_air
                )
                # Find the closest NIST fine-structure component (HAZEL is term-level
                # but its wavelength numerically corresponds to a specific component).
                component_rows = []
                for lv_l in lows:
                    for lv_u in ups:
                        if lv_u.energy_cm <= lv_l.energy_cm:
                            continue
                        wl_v = 1.0e7 / (lv_u.energy_cm - lv_l.energy_cm)
                        wl_a = vacuum_to_air_nm(wl_v)
                        component_rows.append(
                            {
                                "lower_level_id": lv_l.level_id,
                                "upper_level_id": lv_u.level_id,
                                "lower_J": lv_l.J,
                                "upper_J": lv_u.J,
                                "wavelength_air_nm": wl_a,
                                "difference_from_hazel_nm": line["wavelength_nm"]
                                - wl_a,
                            }
                        )
                nearest = min(
                    component_rows, key=lambda r: abs(r["difference_from_hazel_nm"])
                )
                info["nist_all_fine_structure_components_air_nm"] = component_rows
                info["nist_nearest_component"] = nearest
                info["note"] = (
                    "NIST level energies verified; HAZEL line is term-level, but its "
                    "wavelength is closest to the listed J-specific NIST component; "
                    "term centroid shown for reference only. A/f not NIST-verified (GAP-AT-03)."
                )
            extended_lines.append(info)

        comparison = {
            "status": "reference comparison only; HAZEL source files unchanged",
            "helium_atom_vs_io_py_hardcoded_identical": self_check["identical"],
            "helium_atom_vs_io_py_differences": self_check["differences"],
            "python_path_ignores_helium_atom": True,
            "shared_structure": {
                "hazel_terms": ["2^3S", "2^3P", "3^3S", "3^3P", "3^3D"],
                "hazel_lines": [t["line_label"] for t in hazel_atom["transitions"]],
                "nist_baseline_terms": ["2^3S", "2^3P"],
                "nist_baseline_lines": ["10830 triplet (3 fine-structure components)"],
            },
            "fine_structure_2P_comparison": {
                "nist_energies_cm": {
                    str(int(j)): lvl_2p[j].energy_cm for j in (0.0, 1.0, 2.0)
                },
                "nist_relative_to_J0_cm": nist_rel_2p,
                "hazel_relative_to_J0_cm": hazel_rel_2p,
                "hazel_minus_nist_cm": diff_2p,
                "note": "HAZEL file stores 2^3P splittings -0.987913/-1.064340 cm^-1; NIST splittings "
                "-0.9879152/-1.0643407 cm^-1; difference ~1e-6 cm^-1, far below Doppler widths.",
            },
            "line_10830_comparison": diffs_10830,
            "extended_term_splittings": extended_comp,
            "extended_lines_vs_nist_levels": extended_lines,
            "differences_summary": [
                "HAZEL hardcodes a five-term/4-line atom in io_py.f90; hazel/data/helium.atom is not read by the Python path.",
                "HAZEL 10830 A=1.022e7 s^-1 vs NIST A=1.0216e7 s^-1 (HAZEL +0.0391%).",
                "HAZEL 10830 air wavelength 1082.90911 nm vs NIST Ritz/Edlen J0 component 1082.9090955 nm (+1.45e-5 nm).",
                "HAZEL 2^3P relative splittings differ from NIST by ~1e-6..2e-6 cm^-1.",
                "HAZEL transitions are term-level; our baseline model resolves three fine-structure components sharing the 2^3S1 lower level.",
                "HAZEL extended 3^3S/3^3P/3^3D A/f values are not NIST-verified locally (GAP-AT-03); benchmark only.",
            ],
        }
        return comparison

    # ------------------------------------------------------ missing analysis
    def _build_missing_analysis(self) -> list[dict]:
        # Detailed documented gaps aligned with scientific requirements GAP IDs and REQ-COL items
        return [
            {
                "id": "GAP-AT-01",
                "parameter": "Measured He I Landé g-factors",
                "status": "MISSING (LS-coupling estimates DERIVED and used for baseline)",
                "exactly_missing": "Measured Landé g-factors and uncertainties for 2^3S1 and 2^3P0,1,2; NIST ASD level query "
                "(and raw HTML) states Landé factors/compositions are not available for He I in ASD.",
                "required_by": [
                    "M2 magnetic Hamiltonian/sublevels",
                    "M6 Hanle/Zeeman",
                    "M7 line synthesis",
                ],
                "derivable": "Partially: LS-coupling g_J = 1+[J(J+1)+S(S+1)-L(L+1)]/[2J(J+1)] gives 2.0 lower and 0,1.5,1.5 upper; "
                "not measured. g_S=2.002319 alternative would shift g by ~0.12%.",
                "candidate_source": "NIST ASD Landé g compilation or experimental Zeeman measurements; none in local snapshot.",
                "justified_approximation": "LS-coupling estimates with g_L=1, g_S=2 are the scientific-requirements baseline and are explicitly flagged DERIVED; not claimed as measured.",
                "impact": "Magnetic sublevel shifts and Hanle/Zeeman frequency scales inherit LS-coupling approximation (~0.1% or more if configuration mixing).",
                "model_parameter_names": ["AT_measured_lande_g_HeI_2S3_2P3"],
            },
            {
                "id": "GAP-AT-02",
                "parameter": "Quantitative A/f uncertainties",
                "status": "MISSING (qualitative accuracy code AAA retained)",
                "exactly_missing": "Numerical uncertainty columns for NIST Aki(s^-1) and fik; NIST lines CSV returns only Acc=AAA.",
                "required_by": [
                    "M2 radiative parameters uncertainty budget",
                    "M7 synthesis uncertainty propagation",
                ],
                "derivable": "No from acquired NIST CSV; A-from-f consistency is only a rounding check (~5e-6..5e-5 relative) and does not supply independent uncertainty.",
                "candidate_source": "NIST ASD uncertainty documentation or primary transition-probability evaluation; not acquired.",
                "justified_approximation": "No numerical uncertainty inserted; retain qualitative AAA and perform declared sensitivity bounds only.",
                "impact": "Cannot propagate rigorous A/f uncertainty into radiative lifetimes, line widths, line strengths or synthetic spectra.",
                "model_parameter_names": [
                    "AT_HeI_10830_A_uncertainty",
                    "AT_HeI_10830_f_uncertainty",
                ],
            },
            {
                "id": "GAP-AT-03",
                "parameter": "NIST-verified extended five-term transitions (3^3S/3^3P/3^3D)",
                "status": "PARTIAL/MISSING: NIST level energies available; transition A/f not acquired",
                "exactly_missing": "NIST-verified transition probabilities/oscillator strengths and line records for 3888, 7065, 5876 A transitions; "
                "local NIST lines CSV covers only 10830 triplet.",
                "required_by": [
                    "M2-B extended five-term HAZEL-compatible benchmark model",
                    "extended pumping sensitivity",
                ],
                "derivable": "Level wavelengths can be derived from verified NIST DB energies for 3^3 terms, but A/f cannot be derived from energies alone. "
                "HAZEL hardcoded A values available for benchmark only.",
                "candidate_source": "NIST ASD lines query for 1s2s/1s2p/1s2p -> 1s3s/1s3p/1s3d transitions; not acquired.",
                "justified_approximation": "Use HAZEL 2.0 hardcoded values only in explicitly flagged M2-B benchmark mode; never default science baseline.",
                "impact": "Extended five-term model not NIST-verified; baseline M2-A two-term 10830 model unaffected.",
                "model_parameter_names": ["AT_HeI_extended_3S3_3P3_3D3_NIST_A_f"],
            },
            {
                "id": "GAP-AT-04",
                "parameter": "Observed (non-Ritz) He I 10830 wavelength",
                "status": "MISSING in NIST lines CSV (obs_wl field empty); Ritz wavelength available",
                "exactly_missing": "Direct observed wavelength values for the three 10830 components; NIST query returned empty obs_wl(A).",
                "required_by": [
                    "optional comparison with observed laboratory/air wavelengths; not required for Ritz-based energy"
                ],
                "derivable": "Ritz wavelength derived from NIST Ritz wavenumber and independently cross-checked against NIST Ei/Ek; cannot derive observed wavelength.",
                "candidate_source": "Laboratory wavelength measurement or NIST observed wavelength column; not returned locally.",
                "justified_approximation": "Use NIST Ritz vacuum wavelength + Ritz uncertainty; air via Edlen; label origin explicitly as Ritz, never observed.",
                "impact": "No direct observed wavelength; negligible because Ritz wavelength has ~3.52e-7 nm uncertainty and AAA accuracy.",
                "model_parameter_names": ["AT_HeI_10830_observed_wavelength"],
            },
            {
                "id": "GAP-COL-01",
                "parameter": "Complete He I collisional tensor/depolarization/state-to-state rates",
                "status": "MISSING except sparse order-of-magnitude values",
                "exactly_missing": "Rank-resolved (K=1,2 lower; upper levels/coherences) collisional depolarization rates, electron-impact state-to-state/M-resolved inelastic rates, "
                "collisional alignment/coherence transfer matrix, other ionization/excitation/cascade rates.",
                "required_by": [
                    "M5 collision interface",
                    "M4 SEE collisional relaxation",
                    "M6 Hanle depolarization",
                    "population balance",
                ],
                "derivable": "No from local data; requires quantum collision cross sections/rate tables plus perturber densities/temperature.",
                "candidate_source": "Electron-He and He-H collision literature/calculations (Bray et al. 2000 collision strengths; rank-resolved data not acquired).",
                "justified_approximation": "Baseline collision_model=none; only explicitly flagged order-of-magnitude total electron rates are recorded as APPROXIMATED; no zeros silently inserted.",
                "impact": "Collisional depolarization, alignment transfer and high-density populations unsupported quantitatively; collision-free baseline only.",
                "model_parameter_names": [
                    "COL_electron_impact_state_to_state_M_rates",
                    "COL_rank_dependent_depolarization_2S3_2P3",
                    "COL_collisional_alignment_transfer_matrix",
                    "COL_other_ionization_excitation_cascade_rates",
                ],
            },
            {
                "id": "GAP-COL-02",
                "parameter": "He(2^3S)+H spin-exchange depolarization rate",
                "status": "MISSING; Oklopcic et al. 2020 could not find a published rate",
                "exactly_missing": "Elastic spin-exchange rate coefficient for He(2^3S)+H; only an estimated cross section ~1e-15 cm^2 appears in O20 Appendix, not a rate.",
                "required_by": [
                    "M5 collision interface",
                    "Hanle depolarization in neutral-dominated atmospheres",
                ],
                "derivable": "No; requires relative-velocity distribution and energy/rank-resolved cross section; not derivable from ~1e-15 cm^2 estimate alone.",
                "candidate_source": "New quantum collision calculation or literature; none published in O20 at time of writing.",
                "justified_approximation": "None numerically; O20 notes may be negligible vs electrons unless ionization fraction <~0.0025, but no rate is inserted.",
                "impact": "Neutral-dominated upper-atmosphere lower-level depolarization unknown; high-density neutral regimes blocked.",
                "model_parameter_names": ["COL_He2S3_H_spin_exchange_rate"],
            },
            {
                "id": "GAP-COL-03",
                "parameter": "Upper 2^3P collisional/alignment tensor rates and neutral pressure broadening",
                "status": "MISSING",
                "exactly_missing": "Upper-level 2^3P collisional relaxation/alignment tensor rates, neutral elastic/pressure broadening and damping rates.",
                "required_by": [
                    "M5 collision interface",
                    "M7 line profile damping",
                    "upper-level Hanle/Zeeman depolarization",
                ],
                "derivable": "No from local data; requires dedicated He-H/He-neutral and electron collision broadening/tensor studies.",
                "candidate_source": "Atomic/molecular collision and line-broadening literature; not acquired.",
                "justified_approximation": "None quantitative; atomic model carries natural radiative width only; baseline collision_model=none.",
                "impact": "Upper-level collisional alignment and dense-atmosphere line broadening unsupported.",
                "model_parameter_names": ["COL_neutral_pressure_broadening_damping"],
            },
            {
                "id": "GAP-COL-04",
                "parameter": "Photoionization and radiative recombination numerical tables for He metastable states",
                "status": "MISSING (references/thresholds identified only)",
                "exactly_missing": "Wavelength/energy-dependent photoionization cross sections for He(2^3S)/He(2^3P) (threshold ~4.8 eV / ~260 nm only) and "
                "temperature-dependent radiative recombination coefficients to 2^3S/2^3P (~75% triplet footnote only).",
                "required_by": [
                    "M5 ionization/recombination interface",
                    "absolute 2^3S/2^3P population balance",
                ],
                "derivable": "No from local data; requires Norcross 1971 table or calculation, Osterbrock & Ferland recombination table/calculation, "
                "plus external ionizing spectrum/electron density/temperature.",
                "candidate_source": "Norcross 1971 (REF-012); Osterbrock & Ferland (referenced in OH18); not acquired as numerical tables.",
                "justified_approximation": "None; photoionization/recombination omitted in baseline; absolute metastable population not determined by atomic engine alone.",
                "impact": "Absolute 2^3S/2^3P populations and ionization losses cannot be computed; require external atmosphere/ionization model or new tables.",
                "model_parameter_names": [
                    "COL_photoionization_He2S3_2P3_cross_section_table",
                    "COL_radiative_recombination_He_to_2S3_2P3_table",
                ],
            },
        ]

    # -------------------------------------------------- scientific requirements coverage
    def _build_requirements_coverage(
        self, levels_by_sig: dict, transitions: list[AtomicTransition]
    ) -> list[dict]:
        # The internal requirements specification is not distributed with the showcase.
        return []

    def _coverage_for_requirement(self, rid: str, item: dict) -> dict:
        reg = self.registry
        mapping = {
            "REQ-AT-001": {
                "status": "IMPLEMENTED",
                "notes": "Species He I, isotope 4He, ionization stage 0; 3He neglected; registered in registry.species.",
            },
            "REQ-AT-002": {
                "status": "IMPLEMENTED",
                "notes": "Lower 2^3S1 level loaded from NIST DB with energy, J, g, LS Landé g, magnetic sublevels; LS Landé g DERIVED not measured.",
            },
            "REQ-AT-003": {
                "status": "IMPLEMENTED",
                "notes": "Upper 2^3P J=0,1,2 levels loaded with energies/uncertainties; shared lower and fine-structure coherence structure recorded.",
            },
            "REQ-AT-004": {
                "status": "IMPLEMENTED_WITH_FLAG",
                "notes": "Landé g loaded/derived as LS-coupling estimates (2.0; 0,1.5,1.5), flagged DERIVED; measured values MISSING (GAP-AT-01).",
            },
            "REQ-AT-005": {
                "status": "IMPLEMENTED",
                "notes": "Vacuum and air wavelengths for all 3 components; air via Edlen; Ritz vs observed explicitly distinguished; observed field empty recorded.",
            },
            "REQ-AT-006": {
                "status": "IMPLEMENTED_WITH_FLAG",
                "notes": "A_ul=1.0216e7 s^-1, accuracy AAA; quantitative uncertainty MISSING (GAP-AT-02).",
            },
            "REQ-AT-007": {
                "status": "IMPLEMENTED_WITH_FLAG",
                "notes": "f_lu values loaded; A-from-f EQ-022 consistency checked; quantitative uncertainty MISSING (GAP-AT-02).",
            },
            "REQ-AT-008": {
                "status": "IMPLEMENTED_DERIVED",
                "notes": "Reduced dipole matrix element and standard reduced line strength derived from A/f with method/provenance; "
                "ExoData DB s_au column noted as using a different definition and not adopted.",
            },
            "REQ-AT-009": {
                "status": "IMPLEMENTED_DERIVED",
                "notes": "Upper-level lifetimes, branching ratios and natural widths derived from A_ul; uncertainties MISSING.",
            },
            "REQ-AT-010": {
                "status": "IMPLEMENTED_DERIVED",
                "notes": "Fine-structure splittings computed from NIST energies in cm^-1/GHz/km/s.",
            },
            "REQ-AT-011": {
                "status": "IMPLEMENTED_ASSUMPTION",
                "notes": "4He nuclear spin 0; 3He neglected; recorded in species metadata.",
            },
            "REQ-AT-012": {
                "status": "PARTIAL_BENCHMARK_ONLY",
                "notes": "NIST levels for 3^3S/P/D loaded/verified; NIST 3888/7065/5876 A/f MISSING (GAP-AT-03); HAZEL values benchmark only.",
            },
            "REQ-AT-013": {
                "status": "IMPLEMENTED_REFERENCE_ONLY",
                "notes": "HAZEL hardcoded model parsed and compared; original HAZEL file unchanged; differences documented.",
            },
        }
        if rid in mapping:
            return mapping[rid]
        # Collision requirements mapped by status and missing parameter names
        col_map = {
            "REQ-COL-001": "external input required (electron density); not stored as atomic parameter",
            "REQ-COL-002": "external input required (neutral perturber density); not stored as atomic parameter",
            "REQ-COL-003": "external input required (temperature); not stored as atomic parameter",
            "REQ-COL-004": "MISSING: COL_electron_impact_state_to_state_M_rates",
            "REQ-COL-005": "IMPLEMENTED_VERIFIED_QUOTED: COL_e_He2S3_to_2S1_q13a, COL_e_He2S1_to_2S3_q31a, COL_e_He2S1_to_2S3_q31b (thermal values; full T grids not acquired)",
            "REQ-COL-006": "IMPLEMENTED_APPROXIMATED: COL_He2S3_H_Penning_ionization_Q31 (~5e-10 cm^3 s^-1)",
            "REQ-COL-007": "IMPLEMENTED_APPROXIMATED/DERIVED: COL_e_He2S3_spin_exchange_sigma, COL_e_He2S3_spin_exchange_rate_R (order-of-magnitude, not rank-resolved)",
            "REQ-COL-008": "MISSING: COL_He2S3_H_spin_exchange_rate",
            "REQ-COL-009": "IMPLEMENTED_APPROXIMATED: COL_e_He2S3_to_2P3_excitation_rate (~1e-7 cm^3 s^-1 order-of-magnitude)",
            "REQ-COL-010": "MISSING: COL_rank_dependent_depolarization_2S3_2P3",
            "REQ-COL-011": "MISSING: COL_collisional_alignment_transfer_matrix",
            "REQ-COL-012": "MISSING: COL_neutral_pressure_broadening_damping",
            "REQ-COL-013": "MISSING: COL_photoionization_He2S3_2P3_cross_section_table (threshold 4.8 eV context only)",
            "REQ-COL-014": "MISSING: COL_radiative_recombination_He_to_2S3_2P3_table (~75% triplet footnote only)",
            "REQ-COL-015": "IMPLEMENTED_VERIFIED_QUOTED: COL_He2S3_M1_decay_A31 = 1.272e-4 s^-1",
            "REQ-COL-016": "MISSING: COL_other_ionization_excitation_cascade_rates",
        }
        return {
            "status": "IMPLEMENTED_OR_DOCUMENTED_IN_MODEL",
            "notes": col_map.get(
                rid, "Documented in atomic registry/model; see missing_data_analysis"
            ),
        }

    # ---------------------------------------------------- completeness/report
    def _build_completeness(self, reg: AtomicDataRegistry, payload: dict) -> dict:
        baseline_levels = [
            lv for lv in reg.levels.values() if lv.model_scope == "baseline_M2-A"
        ]
        baseline_trans = [
            tr for tr in reg.transitions.values() if tr.model_scope == "baseline_M2-A"
        ]
        required_level_ids = {lv.level_id for lv in baseline_levels}
        required_transition_ids = {tr.transition_id for tr in baseline_trans}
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
        documented_missing = [
            p.name for p in reg.parameters.values() if p.status == QualityStatus.MISSING
        ]
        conflicting = [
            p.name
            for p in reg.parameters.values()
            if p.status == QualityStatus.CONFLICTING or p.conflicts
        ]
        status_counts: dict[str, int] = {}
        for p in reg.parameters.values():
            status_counts[p.status.value] = status_counts.get(p.status.value, 0) + 1
        for lv in baseline_levels:
            for q in lv.quantities.values():
                status_counts[q.status.value] = status_counts.get(q.status.value, 0) + 1
        for tr in baseline_trans:
            for q in tr.quantities.values():
                status_counts[q.status.value] = status_counts.get(q.status.value, 0) + 1
        return {
            "baseline_ready": len(missing_required) == 0 and not conflicting,
            "baseline_scope": "M2-A two-term NIST He I 10830 atomic data model (collision-free baseline)",
            "required_levels": sorted(required_level_ids),
            "required_transitions": sorted(required_transition_ids),
            "missing_required_baseline_fields": sorted(missing_required),
            "documented_missing_parameters": sorted(documented_missing),
            "conflicting_parameters": sorted(conflicting),
            "status_counts": status_counts,
            "collision_model": "none",
            "limitations": [
                "Landé g are LS-coupling DERIVED estimates, not measured (GAP-AT-01).",
                "A/f quantitative uncertainties are MISSING; qualitative accuracy AAA retained (GAP-AT-02).",
                "Collision/depolarization/photoionization/recombination rates are sparse or MISSING (GAP-COL-01..04); baseline collision-free only.",
                "Extended five-term model is benchmark-only; NIST A/f for 3^3 transitions not acquired (GAP-AT-03).",
                "Atomic model is not an emergent planetary spectrum; radiation field/3D transit RT are separate modules (scientific requirements).",
            ],
        }

    def _build_provenance_manifest(self) -> list[dict]:
        return [p.to_dict() for p in self.access.all_verified_provenance()]

    def _build_handler_outputs(self) -> dict:
        # second-layer sanity output recorded separately from scientific model
        return {
            "note": "No full density-matrix/Hanle/Zeeman/RT solver is implemented in atomic model.",
            "atomic_data_layer_complete": True,
            "next_stage": "HAZEL backend adapter (await user instruction): consume this model in density-matrix/SEE/magnetic modules.",
        }
