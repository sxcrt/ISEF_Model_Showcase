"""Integrated engine workflow, batch execution and reference-artifact tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from atomic_physics_engine.collisions import build_depolarization_model
from atomic_physics_engine.engine_workflow import (
    ENGINE_VERSION,
    check_engine_configuration,
    environment_metadata,
    run_batch,
    run_batch_file,
    run_engine,
)
from atomic_physics_engine.errors import ValidationError
from atomic_physics_engine.line_profiles import LineProfileSpec
from atomic_physics_engine.magnetic_interactions import (
    calculate_magnetic_interaction,
)
from atomic_physics_engine.output import SynthesisResult
from atomic_physics_engine.radiation_field import RadiationField, Spectrum
from atomic_physics_engine.stokes_synthesis import (
    SlabGeometry,
    synthesize_polarized_spectrum,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _config(calc_id="test_integrated", **overrides):
    cfg = {
        "schema_version": "1.0",
        "calculation_id": calc_id,
        "atomic_model_file": "data/he_i_10830_atomic_model.json",
        "radiation_field": {
            "type": "collimated_beam",
            "direction": [0.0, 0.0, 1.0],
            "dilution": 0.01,
            "spectrum": {
                "type": "constant_occupation",
                "occupation": 0.01,
                "provenance": "unit test synthetic radiation",
            },
            "label": "unit_test_beam",
            "provenance": {"source": "unit test synthetic fixture"},
        },
        "magnetic_field_T": [0.0, 0.0, 0.005],
        "wavelength_grid_nm": {
            "start_nm": 1082.75,
            "stop_nm": 1083.25,
            "n_points": 7,
            "frame": "vacuum",
        },
        "line_of_sight_world": [0.8660254037844386, 0.0, 0.5],
        "line_profile": {
            "profile_type": "voigt",
            "doppler_width_velocity_m_s": 12000.0,
            "include_natural_broadening": True,
        },
        "slab": {"number_density_m3": 1.0e16, "optical_depth_tau": 0.5},
        "boundary_stokes": [1.0e-9, 0.0, 0.0, 0.0],
        "collisions": {"mode": "none"},
        "synthetic_fixture_note": "unit test synthetic slab",
    }
    cfg.update(overrides)
    return cfg


def _clean_payload(result):
    d = result.to_dict()
    d.pop("output_paths", None)
    return d


def test_preflight_reports_missing_inputs_and_run_refuses():
    cfg = _config()
    del cfg["radiation_field"]
    preflight = check_engine_configuration(cfg)
    assert preflight["complete"] is False
    missing = {m["key"]: m for m in preflight["missing_required_inputs"]}
    assert "radiation_field" in missing
    assert "Stokes synthesis" in missing["radiation_field"]["affected_calculations"]
    assert "Stokes synthesis" in preflight["affected_calculations"]
    with pytest.raises(ValidationError, match="Affected calculations"):
        run_engine(cfg, base_dir=PROJECT_ROOT)

    cfg2 = _config()
    cfg2["collisions"] = {"mode": "invented_magic"}
    p2 = check_engine_configuration(cfg2)
    assert p2["complete"] is False
    assert any(x["key"] == "collisions.mode" for x in p2["invalid_inputs"])
    assert p2["affected_calculations"]

    cfg3 = _config()
    cfg3["magnetic_field_T"] = [0.0, 0.0]
    p3 = check_engine_configuration(cfg3)
    assert p3["complete"] is False
    assert any(x["key"] == "magnetic_field_T" for x in p3["invalid_inputs"])


def test_end_to_end_integration_reuses_single_see_and_preserves_provenance(tmp_path):
    cfg = _config()
    out = tmp_path / "run"
    r1 = run_engine(cfg, base_dir=PROJECT_ROOT, output_dir=out, output_stem="result")
    assert r1.status == "success"
    assert r1.engine_version == ENGINE_VERSION
    assert r1.configuration_preflight["complete"] is True
    assert r1.missing_inputs == []
    assert r1.affected_calculations == []
    assert r1.synthesis_result.provenance["precomputed_magnetic_result_reused"] is True
    assert (
        r1.component_results["atomic_model_and_magnetic_hamiltonian"][
            "single_field_used_once"
        ]
        is True
    )
    assert (
        r1.component_results["hazel_reference_backend"]["used_in_this_calculation"]
        is False
    )
    assert r1.synthesis_result.validation["ok"] is True
    for key in (
        "atomic_data_registry",
        "radiation_field_tensors",
        "statistical_equilibrium_density_matrix",
        "hanle_diagnostics",
        "zeeman_diagnostics",
        "collision_summary",
        "polarized_line_coefficients",
        "propagation_and_stokes_transfer",
        "hazel_reference_backend",
        "validation_and_diagnostics",
    ):
        assert key in r1.component_results
    # Files saved and provenance preserved.
    json_path = out / "result.json"
    h5_path = out / "result.h5"
    assert json_path.exists() and h5_path.exists()
    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved["status"] == "success"
    assert saved["provenance"]["engine_version"] == ENGINE_VERSION
    assert saved["provenance"]["configuration_sha256"] == r1.configuration_sha256
    assert saved["provenance"]["atomic_model_sha256"]
    assert saved["provenance"]["environment"]["python_version"]
    assert saved["provenance"]["hazel_used_for_this_result"] is False
    assert saved["is_observation"] is False
    assert saved["result_origin"] == "generated_computational_result"
    loaded = SynthesisResult.load_hdf5(h5_path)
    assert loaded.validation["ok"] is True
    a, b = r1.synthesis_result.arrays(), loaded.arrays()
    assert all(np.array_equal(a[k], b[k]) for k in ("wavelength", "I", "Q", "U", "V"))

    # Deterministic scientific payload ignoring output_paths.
    r2 = run_engine(cfg, base_dir=PROJECT_ROOT)
    assert json.dumps(_clean_payload(r1), sort_keys=True) == json.dumps(
        _clean_payload(r2), sort_keys=True
    )
    assert environment_metadata()["numeric_library_versions"]["numpy"]


def test_integrated_magnetic_result_is_reused_and_mismatch_is_rejected():
    system = __import__(
        "atomic_physics_engine.atomic_system", fromlist=["HeIAtomicSystem"]
    ).HeIAtomicSystem.load_default()
    rad = RadiationField.collimated_beam(
        [0.0, 0.0, 1.0], Spectrum.constant_occupation(0.01), dilution=0.01
    )
    combined = calculate_magnetic_interaction(
        rad,
        atomic_system=system,
        magnetic_field_T=[0.0, 0.0, 0.005],
        compute_zeeman=False,
    )
    profile = LineProfileSpec(
        doppler_width_velocity_m_s=12000.0, include_natural_broadening=True
    )
    slab = SlabGeometry(number_density_m3=1.0e16, optical_depth_tau=0.5)
    wl = list(np.linspace(1082.8, 1083.2, 5))
    res = synthesize_polarized_spectrum(
        radiation_field=rad,
        magnetic_field_T=[0.0, 0.0, 0.005],
        wavelength_grid_nm=wl,
        line_of_sight_world=[0.8660254, 0.0, 0.5],
        line_profile=profile,
        slab=slab,
        boundary_stokes=[1.0e-9, 0.0, 0.0, 0.0],
        atomic_system=system,
        compute_zeeman_diagnostics=False,
        precomputed_magnetic_result=combined,
        synthetic_fixture_note="unit test reuse",
    )
    assert res.provenance["precomputed_magnetic_result_reused"] is True
    assert res.validation["ok"]
    with pytest.raises(ValidationError, match="magnitude"):
        synthesize_polarized_spectrum(
            radiation_field=rad,
            magnetic_field_T=[0.0, 0.0, 0.01],
            wavelength_grid_nm=wl,
            line_of_sight_world=[0.8660254, 0.0, 0.5],
            line_profile=profile,
            slab=slab,
            boundary_stokes=[1.0e-9, 0.0, 0.0, 0.0],
            atomic_system=system,
            compute_zeeman_diagnostics=False,
            precomputed_magnetic_result=combined,
            synthetic_fixture_note="unit test mismatch",
        )
    with pytest.raises(ValidationError, match="MagneticCalculationResult"):
        synthesize_polarized_spectrum(
            radiation_field=rad,
            magnetic_field_T=[0.0, 0.0, 0.005],
            wavelength_grid_nm=wl,
            line_of_sight_world=[0.8660254, 0.0, 0.5],
            line_profile=profile,
            slab=slab,
            boundary_stokes=[1.0e-9, 0.0, 0.0, 0.0],
            atomic_system=system,
            compute_zeeman_diagnostics=False,
            precomputed_magnetic_result=object(),
            synthetic_fixture_note="unit test invalid",
        )


def test_radiation_builders_support_required_geometry_types():
    from atomic_physics_engine.engine_workflow import build_radiation_field

    spec = {"type": "constant_occupation", "occupation": 0.01}
    iso = build_radiation_field(
        {"type": "uniform_isotropic", "spectrum": spec, "label": "iso"}
    )
    assert iso.tensors_at(2.767e14).anisotropy_ratio == pytest.approx(0.0, abs=1e-12)
    disk = build_radiation_field(
        {
            "type": "stellar_disk",
            "center_direction": [0.0, 0.0, 1.0],
            "angular_radius_deg": 30.0,
            "spectrum": spec,
            "limb_darkening": {"type": "linear", "u": 0.6},
            "n_mu": 12,
            "n_phi": 12,
            "label": "disk",
        }
    )
    assert disk.tensors_at(2.767e14).is_axisymmetric_about_z()
    hem = build_radiation_field(
        {
            "type": "uniform_hemisphere",
            "axis_direction": [0.0, 0.0, 1.0],
            "spectrum": spec,
            "n_mu": 10,
            "n_phi": 10,
            "label": "hem",
        }
    )
    assert hem.tensors_at(2.767e14).anisotropy_ratio == pytest.approx(0.0, abs=1e-10)
    comps = build_radiation_field(
        {
            "type": "from_components",
            "components": [
                {
                    "direction": [0.0, 0.0, 1.0],
                    "solid_angle_sr": 0.1,
                    "spectrum": spec,
                    "label": "c1",
                },
                {
                    "direction": [1.0, 0.0, 0.0],
                    "solid_angle_sr": 0.1,
                    "spectrum": spec,
                    "label": "c2",
                },
            ],
            "isotropic_backgrounds": [{"spectrum": spec, "label": "bg"}],
            "label": "multi",
        }
    )
    assert comps.tensors_at(2.767e14).mean_intensity_J00 > 0
    bb = build_radiation_field(
        {
            "type": "collimated_beam",
            "direction": [0.0, 0.0, 1.0],
            "dilution": 0.01,
            "spectrum": {"type": "blackbody", "temperature_K": 5800.0, "dilution": 0.5},
            "label": "bb",
        }
    )
    assert bb.tensors_at(2.767e14).nbar > 0


def test_collision_builder_explicit_partial_and_wrong_mode():
    from atomic_physics_engine.engine_workflow import build_collision_model

    assert build_collision_model({"mode": "none"}) is None
    model = build_collision_model(
        {
            "mode": "explicit_rates",
            "rates": [{"term_key": "lower", "J": 1.0, "K": 2, "rate_s_inv": 2.0e8}],
            "quality": "sensitivity_assumed",
            "source": "unit test assumed rate",
            "allow_partial": True,
            "partial_scope_note": "unit test partial",
        }
    )
    assert model is not None
    assert model.describe()["quality_flags"]["sensitivity_assumed_processes"]
    with pytest.raises(ValidationError):
        build_collision_model({"mode": "approximate"})


def test_batch_interface_runs_jobs_records_missing_and_failures(tmp_path):
    batch_manifest = {
        "schema_version": "1.0",
        "batch_id": "unit_test_batch",
        "jobs": [
            {"calculation_id": "ok_job", "configuration": _config("ok_job")},
            {
                "calculation_id": "missing_rad_job",
                "configuration": {
                    k: v
                    for k, v in _config("missing_rad_job").items()
                    if k != "radiation_field"
                },
            },
            {
                "calculation_id": "bad_collision_job",
                "configuration": _config(
                    "bad_collision_job",
                    collisions={"mode": "explicit_rates", "rates": []},
                ),
            },
        ],
    }
    out = tmp_path / "batch"
    res = run_batch(batch_manifest, output_dir=out, base_dir=PROJECT_ROOT)
    assert res["job_count"] == 3
    assert res["success_count"] == 1
    assert res["failed_count"] == 2
    jobs = {j["calculation_id"]: j for j in res["jobs"]}
    assert jobs["ok_job"]["status"] == "success"
    assert (out / "ok_job" / "result.json").exists()
    assert (out / "ok_job" / "result.h5").exists()
    assert jobs["missing_rad_job"]["status"] == "missing_inputs"
    assert "radiation_field" in {
        x["key"] for x in jobs["missing_rad_job"]["missing_required_inputs"]
    }
    assert jobs["missing_rad_job"]["affected_calculations"]
    assert jobs["bad_collision_job"]["status"] == "failed"
    assert jobs["bad_collision_job"]["error_type"]
    assert (out / "batch_result.json").exists()
    saved = json.loads((out / "batch_result.json").read_text(encoding="utf-8"))
    assert saved["provenance"]["no_cloud_dependency"] is True

    # File-based batch driver produces identical batch result structure.
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(batch_manifest), encoding="utf-8")
    out2 = tmp_path / "batch2"
    res2 = run_batch_file(manifest_path, output_dir=out2, base_dir=PROJECT_ROOT)
    assert res2["success_count"] == 1
    assert res2["failed_count"] == 2


def test_end_to_end_reference_artifact():
    manifest = json.loads(
        (PROJECT_ROOT / "examples" / "outputs" / "end_to_end_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    result = json.loads(
        (PROJECT_ROOT / "examples" / "outputs" / "end_to_end_result.json").read_text(
            encoding="utf-8"
        )
    )
    assert manifest["status"] == "success"
    assert manifest["checks"]["preflight_complete"] is True
    assert manifest["checks"]["single_see_reused"] is True
    assert manifest["checks"]["deterministic_repeat"] is True
    assert all(manifest["checks"]["hdf5_roundtrip"]["arrays_bitwise_equal"].values())
    assert result["result_origin"] == "generated_computational_result"
    assert result["is_observation"] is False
    assert result["provenance"]["hazel_used_for_this_result"] is False
    synth = result["synthesis_result"]
    assert synth["validation"]["ok"] is True
    assert synth["stokes"]["units"] == "W m^-2 Hz^-1 sr^-1"


def test_validation_campaign_artifact():
    d = json.loads(
        (
            PROJECT_ROOT / "results" / "validation" / "validation_campaign.json"
        ).read_text(encoding="utf-8")
    )
    assert d["status"] == "all_tests_passed"
    assert d["failed_count"] == 0
    assert d["test_count"] >= 30
    required_keys = {
        "expected_behavior",
        "actual_behavior",
        "numerical_tolerance",
        "status",
        "passed",
        "scientific_reference",
        "explanation_of_discrepancies",
    }
    for test in d["tests"]:
        assert required_keys <= set(test)
        assert test["status"] == "PASS"
    assert set(d["category_counts"]) == {
        "atomic_model",
        "radiation",
        "atomic_state",
        "hanle",
        "zeeman",
        "collisions",
        "polarized_synthesis",
    }


def test_hazel_integrated_benchmark_and_collection():
    d = json.loads(
        (
            PROJECT_ROOT / "results" / "validation" / "hazel_integrated_benchmark.json"
        ).read_text(encoding="utf-8")
    )
    b = d["integrated_matched_benchmark"]
    assert b["all_components_passed"] is True
    assert b["single_see_reused"] is True
    assert b["standardized_validation_ok"] is True
    assert all(v < 1e-18 for v in b["max_abs_difference_vs_reference_engine_SI"].values())
    assert set(b["metrics"]["components"]) == {"I", "Q", "U", "V"}
    assert b["stokes_basis_mapping"]["not_silent"] is True
    assert len(d["benchmark_collection"]) >= 4
    coll = json.loads(
        (
            PROJECT_ROOT / "results" / "validation" / "hazel_benchmark_collection.json"
        ).read_text(encoding="utf-8")
    )
    assert any(
        x["benchmark_id"] == "matched_effective_two_term_full_pipeline"
        for x in coll["benchmarks"]
    )


def test_solar_benchmark_assessment_artifact():
    d = json.loads(
        (
            PROJECT_ROOT / "results" / "validation" / "solar_benchmark_assessment.json"
        ).read_text(encoding="utf-8")
    )
    firs = d["firs_2023_09_20"]
    assert firs["level_1_5"]["data_shape_numpy"] == [503, 300, 1019]
    assert firs["level_1_5"]["calibration"]["uncertainty_hdu_present"] is False
    l2 = firs["level_2"]
    assert l2["stokes_cube_shape_numpy"] == [251, 299, 195]
    assert l2["selected_pixel"]["chisq"] > 0
    assert l2["selected_pixel"]["observed_stokes_stats"]["I"]["max_abs"] > 0
    assert (
        "HAZEL Level-2"
        in d["compatibility_with_current_engine"]["firs_level_2_hazel"]["type"]
        or "HAZEL"
        in d["compatibility_with_current_engine"]["firs_level_2_hazel"]["type"]
    )
    gris = d["gregor_gris_2014"]
    assert gris["quiet_sun_20140508"]["fits_file_count"] == 44
    assert gris["sunspot_20140507"]["fits_file_count"] == 160
    compat = d["compatibility_with_current_engine"]
    assert compat["overall_solar_benchmarking_verdict"] == "PARTIAL"
    assert all(
        compat[k]["direct_engine_profile_comparison_attempted"] is False
        for k in ("firs_level_1_5", "firs_level_2_hazel", "gris")
    )


def test_injection_recovery_artifact():
    d = json.loads(
        (PROJECT_ROOT / "results" / "validation" / "injection_recovery.json").read_text(
            encoding="utf-8"
        )
    )
    assert d["test_type"] == "forward_model_parameter_recovery_not_full_inversion"
    assert d["inversion_algorithm_implemented"] is False
    t = d["tests"]
    assert abs(t["field_magnitude"]["relative_error_interpolated"]) < 0.10
    assert t["field_magnitude"]["replicate_std_T"] > 0.0
    assert t["field_orientation"]["successful_case_angular_error_deg"] <= 10.0
    assert "near_magic_angle_50deg" in t["field_orientation"]["failed_cases"]
    assert abs(t["radiation_anisotropy"]["error_deg_best_grid"]) <= 15.0
    assert t["collision_condition"]["exact_grid_match"] is True
    assert (
        t["collision_condition"]["degenerate_regime_probe"]["exact_grid_match"] is False
    )
    assert t["noise_levels"]["failure_conditions"]
    res = {r["gaussian_fwhm_nm"]: r for r in t["spectral_resolution"]["results"]}
    assert res[0.0]["best_grid_B_T"] == pytest.approx(
        t["spectral_resolution"]["injected_B_T"]
    )
    assert res[0.15]["relative_error"] != 0.0


def test_performance_benchmark_artifact():
    d = json.loads(
        (
            PROJECT_ROOT / "results" / "validation" / "performance_benchmarks.json"
        ).read_text(encoding="utf-8")
    )
    hw = d["hardware_and_environment"]
    assert hw["cpu_model"]
    assert hw["logical_cores_os_cpu_count"] >= 1
    assert hw["ram_total_gb"] and hw["ram_total_gb"] > 0
    b = d["benchmarks"]
    assert b["see_solve"]["median_wall_seconds"] > 0
    assert b["single_full_stokes_synthesis_41pt"]["median_wall_seconds"] > 0
    assert len(b["wavelength_resolution_scaling"]) == 5
    assert "collision_enabled_partial_rate_2e8" in b["supported_configuration_variants"]
    assert b["batch_field_scan_sequential"]["n_jobs"] == 8
    assert b["memory"]["python_tracemalloc_peak_mb"] > 0
    analysis = d["analysis"]
    assert "CPU-bound" in analysis["workload_classification"]
    assert analysis["linear_fit_r2"] > 0.8
    assert "gpu" in analysis["gpu_suitability"].lower()
