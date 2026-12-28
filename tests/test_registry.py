"""Registry loading, validation, provenance, conflict and missing handling tests."""

from __future__ import annotations

import copy
import json

import pytest

from atomic_physics_engine.errors import MissingDataError
from atomic_physics_engine.quantities import ParameterRecord, QualityStatus
from atomic_physics_engine.registry import (
    AtomicDataRegistry,
    AtomicLevel,
    AtomicTransition,
)
from synthetic import make_level, make_registry_with_synthetic_levels


def _param(
    name,
    value,
    unit="dimensionless",
    status=QualityStatus.VERIFIED,
    source="SYNTHETIC_FIXTURE",
    **kw,
):
    prov = {"source_key": source, "notes": "SYNTHETIC TEST FIXTURE"}
    return ParameterRecord(
        name=name,
        value=value,
        unit=unit,
        status=status,
        source_key=source,
        provenance=prov,
        target=kw.pop("target", name),
        **kw,
    )


def test_registry_export_load_roundtrip(built_model, tmp_path):
    reg = built_model.registry
    data = reg.to_dict()
    assert data["schema_version"] == "1.0"
    assert data["status_vocabulary"] == [
        "VERIFIED",
        "DERIVED",
        "APPROXIMATED",
        "MISSING",
        "CONFLICTING",
    ]
    assert "He I" in data["species"]
    assert len(data["levels"]) >= 4
    assert len(data["transitions"]) == 3
    loaded = AtomicDataRegistry.from_dict(json.loads(json.dumps(data)))
    assert set(loaded.levels) == set(reg.levels)
    assert set(loaded.transitions) == set(reg.transitions)
    assert set(loaded.parameters) == set(reg.parameters)
    assert loaded.get_transition("HeI_10830_J1_J2").A_ul_s == 10216000.0
    assert loaded.validate().ok
    out = tmp_path / "registry.json"
    reg.export_json(out)
    again = AtomicDataRegistry.from_dict(json.loads(out.read_text(encoding="utf-8")))
    assert again.validate().ok


def test_synthetic_registry_valid_and_parameter_retrieval():
    reg = make_registry_with_synthetic_levels()
    lv = make_level()
    reg.add_level(lv)
    assert reg.get_level("SYN_LEVEL_1").J == 1.0
    assert reg.get_level("SYN_LEVEL_1").energy_cm == 1000.0
    reg.add_parameter(
        _param(
            "SYN_PARAM_A",
            3.0,
            "dimensionless",
            uncertainty=0.1,
            uncertainty_unit="dimensionless",
        )
    )
    assert reg.get_parameter("SYN_PARAM_A").uncertainty == 0.1
    assert reg.require_parameter("SYN_PARAM_A") == 3.0
    assert reg.validate().ok


def test_missing_parameter_never_filled_and_require_raises():
    reg = make_registry_with_synthetic_levels()
    p = _param(
        "SYN_MISSING",
        None,
        "s^-1",
        status=QualityStatus.MISSING,
        missing_exactly="Synthetic missing rate",
        quality_note="documented synthetic gap",
        required_for=["synthetic test"],
    )
    reg.add_parameter(p)
    assert reg.get_parameter("SYN_MISSING").is_missing
    assert reg.get_parameter("SYN_MISSING").value is None
    assert reg.missing_parameter_names() == ["SYN_MISSING"]
    with pytest.raises(MissingDataError):
        reg.require_parameter("SYN_MISSING")
    assert reg.validate().ok  # documented MISSING is allowed (not invented)
    with pytest.raises(ValueError):
        _param("BAD_MISSING", 0.0, "s^-1", status=QualityStatus.MISSING)


def test_conflicting_parameter_not_silently_overwritten():
    reg = make_registry_with_synthetic_levels()
    reg.add_parameter(_param("SYN_CONFLICT", 1.0, "s^-1"))
    reg.add_parameter(_param("SYN_CONFLICT", 2.0, "s^-1"))
    p = reg.get_parameter("SYN_CONFLICT")
    assert p.value == 1.0  # original preserved
    assert p.status == QualityStatus.CONFLICTING
    assert len(p.conflicts) == 1 and p.conflicts[0]["value"] == 2.0
    assert "CONFLICTING_VALUE" in reg.validate().codes("error")
    with pytest.raises(MissingDataError):
        reg.require_parameter("SYN_CONFLICT")
    assert "SYN_CONFLICT" in [x.name for x in reg.conflicting_parameters()]


def test_duplicate_identical_and_conflicting_level_records():
    reg = make_registry_with_synthetic_levels()
    lv1 = make_level()
    reg.add_level(lv1)
    lv_copy = copy.deepcopy(lv1)
    reg.add_level(lv_copy)
    codes = reg.validate().codes("warning")
    assert "DUPLICATE_RECORD" in codes
    lv_conflict = make_level(energy_cm=2000.0)
    reg.add_level(lv_conflict)
    assert reg.get_level("SYN_LEVEL_1").energy_cm == 1000.0
    assert reg.get_level("SYN_LEVEL_1").conflicts
    assert "CONFLICTING_VALUE" in reg.validate().codes("error")


def test_duplicate_physical_transition_detected(built_model):
    data = built_model.registry.to_dict()
    reg = AtomicDataRegistry.from_dict(data)
    tr = reg.get_transition("HeI_10830_J1_J2")
    dup = AtomicTransition.from_dict(tr.to_dict())
    dup.transition_id = "HeI_10830_J1_J2_duplicate"
    dup.quantities = {
        k: ParameterRecord.from_dict(
            {**v.to_dict(), "name": v.name.replace(tr.transition_id, dup.transition_id)}
        )
        for k, v in tr.quantities.items()
    }
    reg.add_transition(dup)
    codes = reg.validate().codes("error")
    assert "DUPLICATE_RECORD" in codes


def test_missing_required_field_and_unit_errors(built_model):
    data = built_model.registry.to_dict()
    reg = AtomicDataRegistry.from_dict(data)
    lv = reg.get_level("HeI_1s2s_23S_J1")
    del lv.quantities["energy_cm"]
    lv.quantities["J"].unit = "J"  # wrong unit
    codes = reg.validate().codes("error")
    assert "MISSING_REQUIRED_FIELD" in codes
    assert "UNIT_MISMATCH" in codes


def test_physical_range_and_quantum_number_validation(built_model):
    data = built_model.registry.to_dict()
    reg = AtomicDataRegistry.from_dict(data)
    lv = reg.get_level("HeI_1s2p_23P_J2")
    lv.quantities["energy_cm"].value = -5.0
    lv.quantities["g_stat"].value = 99.0
    codes = reg.validate().codes("error")
    assert "PHYSICAL_RANGE" in codes
    assert "INVALID_STAT_WEIGHT" in codes


def test_energy_consistency_validation(built_model):
    data = built_model.registry.to_dict()
    reg = AtomicDataRegistry.from_dict(data)
    tr = reg.get_transition("HeI_10830_J1_J1")
    tr.quantities["wavelength_vac_nm"].value += 5.0  # breaks energy/air consistency
    codes = reg.validate().codes("error")
    assert "ENERGY_WAVELENGTH_INCONSISTENT" in codes
    assert "AIR_VACUUM_INCONSISTENT" in codes


def test_provenance_retention_validation(built_model):
    data = built_model.registry.to_dict()
    reg = AtomicDataRegistry.from_dict(data)
    tr = reg.get_transition("HeI_10830_J1_J0")
    tr.source_keys = []
    codes = reg.validate().codes("error")
    assert "PROVENANCE_MISSING" in codes
    # Missing provenance on a parameter
    reg2 = make_registry_with_synthetic_levels()
    p = _param("SYN_NO_SOURCE", 1.0)
    p.source_key = "NOT_REGISTERED"
    reg2.add_parameter(p)
    assert "PROVENANCE_MISSING" in reg2.validate().codes("error")


def test_registry_lookup_and_find_transitions(built_model):
    reg = built_model.registry
    matches = reg.find_transitions(
        species="He I",
        wavelength_nm=1082.9091,
        wavelength_frame="air",
        wavelength_tolerance_nm=0.001,
    )
    assert len(matches) == 1 and matches[0].transition_id == "HeI_10830_J1_J0"
    vac = reg.find_transitions(
        wavelength_nm=1083.321676,
        wavelength_frame="vacuum",
        wavelength_tolerance_nm=0.001,
    )
    assert len(vac) == 1 and vac[0].transition_id == "HeI_10830_J1_J1"
    by_j = reg.find_transitions(lower_J=1.0, upper_J=2.0)
    assert len(by_j) == 1 and by_j[0].transition_id == "HeI_10830_J1_J2"
    assert reg.find_transitions(lower_J=1.0, upper_J=3.0) == []
