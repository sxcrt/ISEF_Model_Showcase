"""Missing-data documentation and no-silent-zero handling tests."""

from __future__ import annotations

import pytest

from atomic_physics_engine.errors import MissingDataError
from atomic_physics_engine.quantities import ParameterRecord, QualityStatus


REQUIRED_MISSING = {
    "AT_measured_lande_g_HeI_2S3_2P3",
    "AT_HeI_10830_A_uncertainty",
    "AT_HeI_10830_f_uncertainty",
    "AT_HeI_extended_3S3_3P3_3D3_NIST_A_f",
    "AT_HeI_10830_observed_wavelength",
    "COL_He2S3_H_spin_exchange_rate",
    "COL_photoionization_He2S3_2P3_cross_section_table",
    "COL_radiative_recombination_He_to_2S3_2P3_table",
    "COL_electron_impact_state_to_state_M_rates",
    "COL_rank_dependent_depolarization_2S3_2P3",
    "COL_collisional_alignment_transfer_matrix",
    "COL_neutral_pressure_broadening_damping",
    "COL_other_ionization_excitation_cascade_rates",
}


def test_all_missing_parameters_documented_and_null(built_model):
    m = built_model
    names = set(m.missing_parameter_names())
    assert REQUIRED_MISSING <= names
    for n in REQUIRED_MISSING:
        p = m.get_parameter(n)
        assert p.status == QualityStatus.MISSING
        assert p.value is None  # never silently zero
        assert p.source_key in m.registry.sources
        assert p.provenance and p.provenance["source_key"] == p.source_key
        assert p.unit
        assert p.required_for
        assert p.missing_exactly or p.quality_note
        assert p.impact or p.missing_exactly or p.quality_note
        with pytest.raises(MissingDataError):
            m.require_parameter(n)
    # Documented available sparse collision values remain available and flagged
    assert m.get_parameter("COL_e_He2S3_to_2S1_q13a").status == QualityStatus.VERIFIED
    assert (
        m.get_parameter("COL_He2S3_H_Penning_ionization_Q31").status
        == QualityStatus.APPROXIMATED
    )
    assert (
        m.get_parameter("COL_e_He2S3_spin_exchange_sigma").status
        == QualityStatus.APPROXIMATED
    )
    assert (
        m.get_parameter("COL_e_He2S3_spin_exchange_rate_R").status
        == QualityStatus.DERIVED
    )
    assert m.get_parameter("COL_He2S3_M1_decay_A31").value == pytest.approx(1.272e-4)
    # baseline collision model explicitly none
    assert m.payload["baseline_requirements"]["collision_model"] == "none"


def test_missing_analysis_covers_every_gap_with_actions(built_model):
    m = built_model
    analysis = m.missing_data_analysis
    gap_ids = {x["id"] for x in analysis}
    assert {
        "GAP-AT-01",
        "GAP-AT-02",
        "GAP-AT-03",
        "GAP-AT-04",
        "GAP-COL-01",
        "GAP-COL-02",
        "GAP-COL-03",
        "GAP-COL-04",
    } <= gap_ids
    for item in analysis:
        for key in (
            "id",
            "parameter",
            "status",
            "exactly_missing",
            "required_by",
            "derivable",
            "candidate_source",
            "justified_approximation",
            "impact",
        ):
            assert item.get(key), f"{item.get('id')} missing field {key}"
    # every MISSING parameter record is referenced by at least one gap analysis entry
    referenced = set()
    for item in analysis:
        referenced.update(item.get("model_parameter_names", []))
    assert set(m.missing_parameter_names()) <= referenced


def test_report_missing_machine_readable(built_model):
    rep = built_model.report_missing()
    assert rep["collision_model"] == "none"
    assert len(rep["parameter_records"]) == len(built_model.missing_parameters())
    assert "Sklarew & Callaway" in str(
        built_model.registry.metadata["collision_depolarization_context"][
            "citation_correction"
        ]
    )
    # Original ExoData collision row still carries original attribution (not modified)
    exc = built_model.get_parameter("COL_e_He2S3_spin_exchange_sigma")
    assert "Dahler" in exc.provenance["original_source_field"]
    assert "Sklarew & Callaway" in exc.provenance["citation_correction"]


def test_parameter_record_rules():
    prov = {"source_key": "SYNTHETIC_FIXTURE"}
    with pytest.raises(ValueError):
        ParameterRecord(
            name="BAD",
            value=0.0,
            unit="s^-1",
            status=QualityStatus.MISSING,
            source_key="SYNTHETIC_FIXTURE",
            provenance=prov,
        )
    missing = ParameterRecord(
        name="GOOD",
        value=None,
        unit="s^-1",
        status=QualityStatus.MISSING,
        source_key="SYNTHETIC_FIXTURE",
        provenance=prov,
        missing_exactly="synthetic gap",
    )
    assert missing.is_missing and missing.value is None
    with pytest.raises(MissingDataError):
        missing.require_value()
    conflict = ParameterRecord(
        name="CONF",
        value=1.0,
        unit="s^-1",
        status=QualityStatus.CONFLICTING,
        source_key="SYNTHETIC_FIXTURE",
        provenance=prov,
        conflicts=[{"value": 2.0}],
    )
    with pytest.raises(MissingDataError):
        conflict.require_value()
