"""He I 10830 A model content, lookup, provenance and round-trip tests."""

from __future__ import annotations

import json
import math

import pytest

from atomic_physics_engine.errors import MissingDataError
from atomic_physics_engine.he_i import load_model
from atomic_physics_engine.quantities import QualityStatus
from atomic_physics_engine.units import vacuum_to_air_nm


NIST_LEVELS = {
    "HeI_1s2s_23S_J1": (1.0, 159855.971776, 4.3e-5, 2.0, "1s2s", "2^3S", "even"),
    "HeI_1s2p_23P_J0": (0.0, 169087.82825101, 2.335e-5, 0.0, "1s2p", "2^3P", "odd"),
    "HeI_1s2p_23P_J1": (1.0, 169086.84033581, 2.335e-5, 1.5, "1s2p", "2^3P", "odd"),
    "HeI_1s2p_23P_J2": (2.0, 169086.76391031, 2.335e-5, 1.5, "1s2p", "2^3P", "odd"),
}


def test_model_loads_and_levels_match_nist(built_model):
    m = built_model
    assert m.model_id == "he_i_10830_m2a_nist"
    assert m.mode == "M2-A"
    assert m.species == "He I"
    assert m.payload["isotope"] == "4He"
    assert len(m.levels) == 4
    assert len(m.transitions) == 3
    for lid, (J, energy, unc, g_ls, config, term, parity) in NIST_LEVELS.items():
        lv = m.get_level(lid)
        assert lv.J == J
        assert lv.energy_cm == pytest.approx(energy, abs=1e-9)
        assert lv.energy_unc_cm == pytest.approx(unc, rel=1e-9)
        assert lv.configuration == config
        assert lv.term == term
        assert lv.parity == parity
        expected_L = 0.0 if term == "2^3S" else 1.0
        assert lv.L == expected_L
        assert lv.S == 1.0
        assert lv.g_stat == 2 * J + 1
        assert lv.lande_g == pytest.approx(g_ls, abs=1e-12)
        assert lv.lande_g_status == "DERIVED"
        assert lv.quantities["lande_g"].status == QualityStatus.DERIVED
        assert lv.quantities["energy_cm"].status == QualityStatus.VERIFIED
        assert lv.quantities["lande_g_uncertainty"].status == QualityStatus.MISSING
        assert len(lv.magnetic_sublevels) == int(round(2 * J + 1))


def test_transitions_match_nist_and_derived_quantities(built_model):
    m = built_model
    expected = {
        "HeI_10830_J1_J0": (
            0.0,
            1083.205748169953,
            1082.9090955008473,
            0.059902,
            1.0,
            3,
        ),
        "HeI_10830_J1_J1": (
            1.0,
            1083.3216760698845,
            1083.0249919590178,
            0.17974,
            3.0,
            3,
        ),
        "HeI_10830_J1_J2": (
            2.0,
            1083.3306453913915,
            1083.0339588478796,
            0.29958,
            5.0,
            3,
        ),
    }
    for tid, (Ju, wvac, wair, f, gu, gl) in expected.items():
        tr = m.get_transition(tid)
        assert m.get_level(tr.upper_level_id).J == Ju
        assert m.get_level(tr.lower_level_id).J == 1.0
        assert tr.wavelength_vac_nm == pytest.approx(wvac, abs=1e-12)
        assert tr.wavelength_air_nm == pytest.approx(wair, abs=1e-9)
        assert tr.wavelength_air_nm == pytest.approx(vacuum_to_air_nm(wvac), abs=1e-9)
        assert tr.wavelength_kind == "ritz"
        assert tr.observed_wavelength_nm is None
        assert tr.ritz_wavelength_nm == pytest.approx(wvac, abs=1e-12)
        assert tr.A_ul_s == 10216000.0
        assert tr.f_lu == pytest.approx(f, rel=1e-12)
        assert tr.g_lower == gl and tr.g_upper == gu
        assert tr.accuracy_code == "AAA"
        assert tr.wavelength_unc_nm == pytest.approx(3.52e-7, rel=1e-3)
        assert tr.quantities["A_ul_s"].status == QualityStatus.VERIFIED
        assert tr.quantities["f_lu"].status == QualityStatus.VERIFIED
        assert tr.quantities["wavelength_vac_nm"].status == QualityStatus.VERIFIED
        assert tr.quantities["wavelength_air_nm"].status == QualityStatus.DERIVED
        assert tr.quantities["A_ul_unc_s"].status == QualityStatus.MISSING
        assert tr.quantities["f_lu_unc"].status == QualityStatus.MISSING
        # radiative derived parameters
        assert tr.quantities["f_ul_signed"].value == pytest.approx(
            -(gl / gu) * f, rel=1e-12
        )
        assert tr.quantities["B_ul_SI"].value > 0
        assert tr.quantities["B_lu_SI"].value == pytest.approx(
            (gu / gl) * tr.quantities["B_ul_SI"].value
        )
        assert tr.quantities["reduced_dipole_C_m"].value > 0
        assert tr.quantities["line_strength_au"].value > 0
        # magnetic sensitivity
        assert tr.quantities["delta_g"].value == pytest.approx(
            m.get_level(tr.upper_level_id).lande_g - 2.0, abs=1e-12
        )
        assert tr.selection_rules["allowed"] is True

    # A-from-f EQ-022 consistency for all three NIST rounded values
    consistency = m.derived_quantities["A_from_f_consistency"]
    assert len(consistency) == 3
    for tid, item in consistency.items():
        assert item["relative_difference"] < 1e-3

    # shared lower level joint treatment
    lower_ids = {tr.lower_level_id for tr in m.transitions.values()}
    assert len(lower_ids) == 1


def test_lifetimes_widths_branching_and_splittings(built_model):
    m = built_model
    d = m.derived_quantities
    tau_expected = 1.0 / 10216000.0
    assert tau_expected == pytest.approx(9.7885669538e-8, rel=1e-9)
    for uid, item in d["upper_level_lifetimes"].items():
        assert item["value"] == pytest.approx(tau_expected, rel=1e-12)
        assert item["status"] == "DERIVED"
        assert item["uncertainty"] is None
        assert item["uncertainty_status"] == "MISSING"
    for uid, br in d["branching_ratios"].items():
        assert list(br.values()) == [1.0]
    width = next(iter(d["natural_widths"].values()))
    assert width["natural_width_angular_s_inv"] == 10216000.0
    assert width["natural_width_FWHM_MHz"] == pytest.approx(1.6259269, rel=1e-6)
    assert width["natural_width_FWHM_km_s"] == pytest.approx(1.76e-3, rel=2e-3)
    fs = d["fine_structure_splittings"]
    assert fs["J1_minus_J0"]["value_cm"] == pytest.approx(-0.9879152000, rel=1e-9)
    assert fs["J1_minus_J0"]["value_GHz"] == pytest.approx(-29.61695261, rel=1e-6)
    assert fs["J1_minus_J0"]["value_km_s"] == pytest.approx(-32.08, rel=1e-3)
    assert fs["J2_minus_J1"]["value_cm"] == pytest.approx(-0.0764255000, rel=1e-9)
    assert fs["J2_minus_J1"]["value_GHz"] == pytest.approx(-2.29117885, rel=1e-6)
    assert fs["J2_minus_J1"]["value_km_s"] == pytest.approx(-2.482, rel=1e-3)
    coh = d["coherence_structure"]
    assert coh["2^3S"]["level_J_values"] == [1.0]
    assert coh["2^3S"]["pairs"][0]["allowed_K"] == [0, 1, 2]
    assert coh["2^3P"]["level_J_values"] == [0.0, 1.0, 2.0]
    # upper J=2 diagonal pair supports K=0..4
    j2pair = [p for p in coh["2^3P"]["pairs"] if p["J_pair"] == [2.0, 2.0]][0]
    assert j2pair["allowed_K"] == [0, 1, 2, 3, 4]


def test_transition_lookup(built_model):
    m = built_model
    tr = m.get_transition_by_wavelength(1082.9090955, frame="air", tolerance_nm=0.001)
    assert tr.transition_id == "HeI_10830_J1_J0"
    tr2 = m.get_transition_by_wavelength(
        1083.3216761, frame="vacuum", tolerance_nm=0.001
    )
    assert tr2.transition_id == "HeI_10830_J1_J1"
    tr3 = m.get_transition_by_J(1.0, 2.0)
    assert tr3.transition_id == "HeI_10830_J1_J2"
    with pytest.raises(KeyError):
        m.get_transition_by_wavelength(1082.9091, frame="air", tolerance_nm=5.0)
    with pytest.raises(KeyError):
        m.get_transition_by_wavelength(999.0, frame="air")
    with pytest.raises(KeyError):
        m.get_transition_by_J(1.0, 3.0)
    found = m.find_transitions(
        wavelength_nm=1083.0339588,
        wavelength_frame="air",
        wavelength_tolerance_nm=0.001,
    )
    assert [x.transition_id for x in found] == ["HeI_10830_J1_J2"]


def test_provenance_retention(built_model):
    m = built_model
    files = m.provenance_files
    assert len(files) == 7
    by_id = {f["file_id"]: f for f in files}
    # Raw NIST SRD snapshots (165, 174) are intentionally not redistributed.
    assert 165 not in by_id and 174 not in by_id
    for fid in (694, 748, 997, 999, 1000, 1001, 1002):
        assert fid in by_id
    assert (
        by_id[999]["sha256"]
        == "5773743863ff0fff08e0ba55e5e04276367505c7407eade48f43746018d097cf"
    )
    assert (
        by_id[694]["sha256"]
        == "7783cee5046d5ef1b9e80850c0912ba505c4a13b9efdd749a48e4f5af73103bf"
    )
    for f in files:
        assert len(f["sha256"]) == 64
        assert f["relative_path"].startswith("data/")
        assert not f["relative_path"].startswith("data/atomic/NIST/")
    for lv in m.levels.values():
        assert lv.source_keys and all(k in m.registry.sources for k in lv.source_keys)
        for q in lv.quantities.values():
            assert q.source_key in m.registry.sources
            assert q.provenance and q.provenance["source_key"] == q.source_key
    for tr in m.transitions.values():
        assert set(tr.source_keys) <= set(m.registry.sources)
        for q in tr.quantities.values():
            assert q.source_key in m.registry.sources
            assert q.provenance
        # Raw NIST source values preserved
        assert tr.source_values["nist_cleaned_fields"]["Aki(s^-1)"] == "1.0216e+07"
        assert tr.source_values["nist_ritz_wn_A_field"] < 0
        assert tr.source_values["nist_observed_wavelength_field"] == ""


def test_validation_completeness_and_export_roundtrip(built_model, tmp_path):
    m = built_model
    report = m.validate()
    assert report.ok
    assert len(report.errors) == 0 and len(report.warnings) == 0
    comp = m.validate_completeness()
    assert comp["baseline_ready"] is True
    assert comp["missing_required_baseline_fields"] == []
    assert comp["conflicting_parameters"] == []
    assert comp["collision_model"] == "none"
    assert len(comp["documented_missing_parameters"]) >= 13

    out = tmp_path / "he_i_model.json"
    m.export_json(out)
    loaded = load_model(out)
    assert loaded.summary() == m.summary()
    assert loaded.validate().ok
    assert loaded.validate_completeness()["baseline_ready"] is True
    assert set(loaded.levels) == set(m.levels)
    assert set(loaded.transitions) == set(m.transitions)
    assert loaded.get_transition("HeI_10830_J1_J2").wavelength_vac_nm == pytest.approx(
        1083.3306453913915, abs=1e-12
    )
    assert loaded.missing_parameter_names() == m.missing_parameter_names()
    assert loaded.provenance_files == m.provenance_files
    with pytest.raises(MissingDataError):
        loaded.require_parameter("COL_He2S3_H_spin_exchange_rate")


def test_hazel_reference_and_extended_benchmark(built_model):
    m = built_model
    hz = m.hazel_reference
    assert hz["helium_atom_vs_io_py"]["identical"] is True
    assert hz["io_py_hardcoded_parsed"]["reads_helium_atom"] is False
    assert "caution" in m.extended_benchmark
    assert m.extended_benchmark["status"] == "BENCHMARK_ONLY"
    assert len(m.extended_benchmark["transitions"]) == 3
    for line in m.extended_benchmark["transitions"].values():
        assert line["A_ul_s"]["status"] == "APPROXIMATED"
        assert line["f_lu"]["status"] == "MISSING"
    assert len(m.extended_benchmark["levels"]) == 7  # 3^3S (1) + 3^3P (3) + 3^3D (3)
    comp = hz["comparison_to_nist_baseline"]
    assert comp["fine_structure_2P_comparison"]["hazel_minus_nist_cm"][
        "1"
    ] == pytest.approx(2.2e-6, abs=1e-8)
    assert comp["line_10830_comparison"][
        "A_relative_difference_hazel_minus_nist"
    ] == pytest.approx(0.0003915, rel=1e-3)
    assert comp["line_10830_comparison"]["wavelength_air_difference_nm"] > 0
    assert "3^3P" in comp["extended_term_splittings"]
    assert "3^3D" in comp["extended_term_splittings"]
    for line in comp["extended_lines_vs_nist_levels"]:
        assert "nist_term_centroid_wavelength_air_nm" in line
        assert line["nist_transition_A_f_status"].startswith("MISSING")
        nearest = line["nist_nearest_component"]
        assert abs(nearest["difference_from_hazel_nm"]) < 1e-4
        assert len(line["nist_all_fine_structure_components_air_nm"]) >= 3


def test_requirement_coverage_present(built_model):
    cov = built_model.requirement_coverage
    ids = {x["requirement_id"] for x in cov}
    for i in range(1, 14):
        assert f"REQ-AT-{i:03d}" in ids
    for i in range(1, 17):
        assert f"REQ-COL-{i:03d}" in ids
    missing_analysis = built_model.missing_data_analysis
    gap_ids = {x["id"] for x in missing_analysis}
    for gid in (
        "GAP-AT-01",
        "GAP-AT-02",
        "GAP-AT-03",
        "GAP-AT-04",
        "GAP-COL-01",
        "GAP-COL-02",
        "GAP-COL-03",
        "GAP-COL-04",
    ):
        assert gid in gap_ids
