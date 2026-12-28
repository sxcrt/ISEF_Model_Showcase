"""polarized-synthesis stage Stokes synthesis, output schema, reproducibility and HAZEL artifact tests."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from atomic_physics_engine.atomic_system import HeIAtomicSystem
from atomic_physics_engine.collisions import build_depolarization_model
from atomic_physics_engine.errors import ValidationError
from atomic_physics_engine.line_profiles import LineProfileSpec
from atomic_physics_engine.output import validate_standard_output
from atomic_physics_engine.radiation_field import RadiationField, Spectrum
from atomic_physics_engine.stokes_synthesis import (
    OUR_SYNTHESIS_BACKEND_ID,
    OUR_SYNTHESIS_VERSION,
    SlabGeometry,
    synthesize_polarized_spectrum,
    validate_wavelength_grid,
)
from atomic_physics_engine.units import air_to_vacuum_nm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SYSTEM = HeIAtomicSystem.load_default()
THETA = math.radians(60.0)
LOS = [math.sin(THETA), 0.0, math.cos(THETA)]
BEAM = RadiationField.collimated_beam(
    [0.0, 0.0, 1.0],
    Spectrum.constant_occupation(0.01),
    dilution=0.01,
)
WL_GRID = np.linspace(1082.6, 1083.4, 41)
PROFILE = LineProfileSpec(
    doppler_width_velocity_m_s=12000.0,
    include_natural_broadening=True,
)


def _synthesize(**overrides):
    params = dict(
        radiation_field=BEAM,
        magnetic_field_T=[0.0, 0.0, 0.005],
        wavelength_grid_nm=WL_GRID,
        line_of_sight_world=LOS,
        north_hint_world=[0.0, 0.0, 1.0],
        line_profile=PROFILE,
        slab=SlabGeometry(number_density_m3=1.0e16, optical_depth_tau=0.5),
        boundary_stokes=[1.0e-9, 0.0, 0.0, 0.0],
        output_normalization="physical",
        compute_zeeman_diagnostics=False,
        atomic_system=SYSTEM,
        synthetic_fixture_note="deterministic synthetic test fixture, not an observation",
    )
    params.update(overrides)
    return synthesize_polarized_spectrum(**params)


def test_wavelength_grid_and_slab_geometry_validation():
    wl, wl_vac, nu = validate_wavelength_grid([1082.8, 1082.9, 1083.0], frame="air")
    assert wl.tolist() == [1082.8, 1082.9, 1083.0]
    assert np.all(wl_vac > wl)
    assert np.all(np.diff(nu) < 0.0)
    for bad in ([1083.0], [1083.0, 1082.9], [0.0, 1083.0], [1083.0, 1083.0]):
        with pytest.raises(ValidationError):
            validate_wavelength_grid(bad)
    with pytest.raises(ValidationError):
        validate_wavelength_grid([1082.8, 1083.0], frame="invalid")
    with pytest.raises(ValidationError):
        validate_wavelength_grid([1082.8, float("nan")])

    with pytest.raises(ValidationError):
        SlabGeometry(number_density_m3=1e16)
    with pytest.raises(ValidationError):
        SlabGeometry(number_density_m3=1e16, length_m=1.0, optical_depth_tau=1.0)
    with pytest.raises(ValidationError):
        SlabGeometry(number_density_m3=0.0, length_m=1.0)
    with pytest.raises(ValidationError):
        SlabGeometry(number_density_m3=1e16, length_m=-1.0)
    with pytest.raises(ValidationError):
        SlabGeometry(number_density_m3=1e16, optical_depth_tau=0.0)
    with pytest.raises(ValidationError):
        SlabGeometry(
            number_density_m3=1e16,
            optical_depth_tau=1.0,
            optical_depth_reference="min_eta_I",
        )
    ok = SlabGeometry(number_density_m3=1e16, optical_depth_tau=1.0)
    assert ok.mode == "optical_depth_tau"
    assert ok.to_dict()["mode"] == "optical_depth_tau"


def test_basic_synthesis_standard_output_and_determinism():
    r1 = _synthesize()
    r2 = _synthesize()
    assert r1.is_success
    assert r1.validation["ok"] is True
    assert validate_standard_output(r1)["ok"] is True
    arrays = r1.arrays()
    assert set(arrays) == {"wavelength", "I", "Q", "U", "V"}
    for name in ("wavelength", "I", "Q", "U", "V"):
        assert arrays[name].shape == (WL_GRID.size,)
        assert np.all(np.isfinite(arrays[name]))
    assert np.all(np.diff(arrays["wavelength"]) > 0.0)
    assert np.max(arrays["V"]) > 1.0e-13
    assert abs(np.max(arrays["Q"])) > 1.0e-12
    assert r1.stokes["columns"] == ["I", "Q", "U", "V"]
    assert r1.stokes["units"].startswith("W m^-2")
    assert r1.wavelength["unit"] == "nm"
    assert r1.wavelength["frame"] == "vacuum"
    assert r1.backend["identifier"] == OUR_SYNTHESIS_BACKEND_ID
    assert r1.backend["software_version"] == OUR_SYNTHESIS_VERSION
    assert r1.backend["hazel_used"] is False
    assert r1.provenance["hazel_used_for_this_result"] is False
    assert r1.provenance["calculation_date"] == "2026-12-24"
    assert (
        "not a complete exoplanet transit" in r1.assumptions["scientific_scope"].lower()
    )
    assert r1.input_configuration["slab"]["mode"] == "optical_depth_tau"
    assert r1.input_configuration["derived_slab_length_m"] > 0.0
    assert r1.input_configuration["wavelength_grid"]["n_points"] == WL_GRID.size
    assert r1.diagnostics["convergence"]["matrix_exponential_converged"] is True
    assert r1.diagnostics["convergence"]["stokes_finite"] is True
    assert r1.diagnostics["convergence"]["stokes_dimensions_valid"] == [WL_GRID.size, 4]
    assert any("Synthetic fixture note" in w for w in r1.warnings)
    # Identical inputs -> bitwise identical Stokes arrays and JSON-serializable payload.
    a1, a2 = r1.arrays(), r2.arrays()
    for key in ("I", "Q", "U", "V"):
        assert np.array_equal(a1[key], a2[key])
    payload_text = json.dumps(r1.to_dict(), allow_nan=False)
    assert json.loads(payload_text) == json.loads(
        json.dumps(r2.to_dict(), allow_nan=False)
    )


def test_zero_field_radiation_and_collision_dependence():
    # Zero field along a symmetric beam/LOS geometry: Stokes Q is present from
    # radiative alignment, while V (circular polarization) is essentially zero.
    zero = _synthesize(magnetic_field_T=[0.0, 0.0, 0.0])
    st_zero = zero.arrays()
    field = _synthesize()
    st_field = field.arrays()
    assert np.max(np.abs(st_zero["V"])) < 1.0e-20
    assert np.max(np.abs(st_zero["Q"])) > 1.0e-12
    assert np.max(np.abs(st_field["V"])) > 1.0e-13
    assert np.max(np.abs(st_field["V"] - st_zero["V"])) > 1.0e-13
    assert np.max(np.abs(st_field["Q"] - st_zero["Q"])) > 1.0e-14

    # Isotropic unpolarized radiation at zero field -> unpolarized line only.
    iso = RadiationField.uniform_isotropic(Spectrum.constant_occupation(1.0e-4))
    r_iso = _synthesize(radiation_field=iso, magnetic_field_T=[0.0, 0.0, 0.0])
    st_iso = r_iso.arrays()
    i_range = float(np.max(st_iso["I"]) - np.min(st_iso["I"]))
    assert i_range > 0.0
    for name in ("Q", "U", "V"):
        assert np.max(np.abs(st_iso[name])) < 1.0e-9 * max(i_range, 1e-30)

    # Weaker pumping (smaller dilution) changes the line amplitude.
    weak_beam = RadiationField.collimated_beam(
        [0.0, 0.0, 1.0],
        Spectrum.constant_occupation(0.01),
        dilution=0.001,
    )
    r_weak = _synthesize(radiation_field=weak_beam, magnetic_field_T=[0.0, 0.0, 0.0])
    assert np.max(np.abs(r_weak.arrays()["I"] - st_zero["I"])) > 1.0e-13

    # Explicit sensitivity-assumed collision depolarization changes polarization.
    collision = build_depolarization_model(
        {("lower", 1.0, 2): 2.0e8},
        quality="sensitivity_assumed",
        allow_partial=True,
        allow_sensitivity_assumed=True,
    )
    r_coll = _synthesize(collisions=collision)
    st_coll = r_coll.arrays()
    assert np.max(np.abs(st_coll["Q"] - st_field["Q"])) > 1.0e-12
    assert np.max(np.abs(st_coll["I"] - st_field["I"])) > 1.0e-13
    assert (
        r_coll.input_configuration["collision_configuration"]["allow_partial"] is True
    )
    assert any("partial" in w.lower() for w in r_coll.warnings)
    assert any("Synthetic fixture note" in w for w in r_coll.warnings)


def test_optical_depth_length_equivalence_normalization_and_air_frame(tmp_path):
    r_tau = _synthesize()
    derived_length = float(r_tau.input_configuration["derived_slab_length_m"])
    r_len = _synthesize(
        slab=SlabGeometry(number_density_m3=1.0e16, length_m=derived_length)
    )
    a_tau, a_len = r_tau.arrays(), r_len.arrays()
    for key in ("I", "Q", "U", "V"):
        assert np.allclose(a_tau[key], a_len[key], rtol=1e-10, atol=1e-25)
    assert r_len.input_configuration["slab"]["mode"] == "length_m"

    # Relative normalization divides physical Stokes by the constant boundary I.
    boundary_I = 2.0e-9
    physical = _synthesize(boundary_stokes=[boundary_I, 0.0, 0.0, 0.0])
    relative = _synthesize(
        boundary_stokes=[boundary_I, 0.0, 0.0, 0.0],
        output_normalization="relative_to_boundary_I",
    )
    ap, ar = physical.arrays(), relative.arrays()
    for key in ("I", "Q", "U", "V"):
        assert np.allclose(ar[key], ap[key] / boundary_I, rtol=1e-12, atol=1e-15)
    assert "dimensionless" in relative.stokes["units"]
    assert relative.diagnostics["normalization_factor"] == pytest.approx(boundary_I)
    assert np.allclose(
        np.asarray(
            relative.diagnostics["physical_stokes_W_m-2_Hz-1_sr-1"]["I"], dtype=float
        ),
        ap["I"],
        rtol=1e-12,
    )

    # Air-frame input/output preserves the requested wavelength axis and maps
    # to vacuum via the documented Edlen conversion; physics matches vacuum run.
    wl_air = np.linspace(1082.6, 1083.4, 9)
    r_air = _synthesize(wavelength_grid_nm=wl_air, wavelength_frame="air")
    assert r_air.wavelength["frame"] == "air"
    assert np.allclose(r_air.arrays()["wavelength"], wl_air)
    wl_vac = air_to_vacuum_nm(wl_air)
    assert np.allclose(r_air.wavelength["vacuum_values_nm"], wl_vac)
    r_vac = _synthesize(wavelength_grid_nm=wl_vac, wavelength_frame="vacuum")
    for key in ("I", "Q", "U", "V"):
        assert np.allclose(r_air.arrays()[key], r_vac.arrays()[key], rtol=1e-11)

    # Non-constant boundary I is rejected for relative normalization.
    with pytest.raises(ValidationError):
        _synthesize(
            boundary_stokes=[[1e-9, 0.0, 0.0, 0.0]] * (WL_GRID.size - 1)
            + [[2e-9, 0.0, 0.0, 0.0]],
            output_normalization="relative_to_boundary_I",
        )


def test_spectral_sampling_consistency_and_hdf5_roundtrip(tmp_path):
    coarse_wl = np.linspace(1082.6, 1083.4, 21)
    fine_wl = np.linspace(1082.6, 1083.4, 81)
    # Coarse wavelengths coincide with every fourth fine wavelength.
    assert np.allclose(fine_wl[::4], coarse_wl)
    common = dict(
        slab=SlabGeometry(number_density_m3=1.0e16, length_m=2.0e13),
        output_normalization="physical",
    )
    r_coarse = _synthesize(wavelength_grid_nm=coarse_wl, **common)
    r_fine = _synthesize(wavelength_grid_nm=fine_wl, **common)
    ac, af = r_coarse.arrays(), r_fine.arrays()
    for key in ("I", "Q", "U", "V"):
        assert np.allclose(af[key][::4], ac[key], rtol=1e-11, atol=1e-25)

    h5_path = tmp_path / "stokes_synthesis.h5"
    r_fine.save_hdf5(h5_path)
    loaded = type(r_fine).load_hdf5(h5_path)
    assert loaded.is_success
    assert loaded.validation["ok"] is True
    # Canonical metadata JSON is identical after HDF5 roundtrip (tuples may
    # deserialize as lists; JSON semantics are unchanged).
    assert json.dumps(loaded.to_dict(), sort_keys=True, allow_nan=False) == json.dumps(
        r_fine.to_dict(), sort_keys=True, allow_nan=False
    )
    for key in ("I", "Q", "U", "V"):
        assert np.array_equal(loaded.arrays()[key], r_fine.arrays()[key])

    json_path = tmp_path / "stokes_synthesis.json"
    r_fine.save(json_path)
    loaded_json = type(r_fine).load(json_path)
    assert loaded_json.validation["ok"] is True
    assert json.dumps(
        loaded_json.to_dict(), sort_keys=True, allow_nan=False
    ) == json.dumps(r_fine.to_dict(), sort_keys=True, allow_nan=False)
    for key in ("I", "Q", "U", "V"):
        assert np.allclose(loaded_json.arrays()[key], r_fine.arrays()[key])


def test_invalid_synthesis_inputs_are_rejected():
    with pytest.raises(ValidationError):
        _synthesize(wavelength_grid_nm=[1082.8, 1082.9], boundary_stokes=[1, 2, 0, 0])
    with pytest.raises(ValidationError):
        _synthesize(boundary_stokes=[1.0, 0.0, 0.0])  # wrong length
    with pytest.raises(ValidationError):
        _synthesize(boundary_stokes=[-1.0, 0.0, 0.0, 0.0])  # negative I
    with pytest.raises(ValidationError):
        _synthesize(boundary_stokes=[1.0, 0.9, 0.9, 0.0])  # unphysical polarization
    with pytest.raises(ValidationError):
        _synthesize(output_normalization="arbitrary")
    with pytest.raises(ValidationError):
        _synthesize(line_profile="not a profile")
    with pytest.raises(ValidationError):
        _synthesize(slab="not a slab")
    with pytest.raises(ValidationError):
        _synthesize(radiation_field="not a radiation field")
    with pytest.raises(ValidationError):
        _synthesize(magnetic_field_T=[0.0, 0.0])
    with pytest.raises(ValidationError):
        _synthesize(line_of_sight_world=[0.0, 0.0, 0.0])


def test_hazel_stokes_comparison_artifact_documents_and_passes():
    path = (
        PROJECT_ROOT
        / "results"
        / "validation"
        / "hazel_comparison_stokes_synthesis.json"
    )
    assert path.exists()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["benchmark_stage"] == "POLARIZED_SYNTHESIS_BENCHMARK"
    assert payload["hazel_reference"]["source_modified"] is False
    transfer = payload["transfer_validation_using_hazel_coefficients"]
    matched = payload["matched_synthesis_comparison"]
    assert transfer["all_components_passed"] is True
    assert matched["all_components_passed"] is True
    for name in ("I", "Q", "U", "V"):
        t = transfer["components"][name]
        assert t["passed"] is True
        assert t["max_abs_difference_over_peak_I"] < 1.0e-10
        m = matched["components"][name]
        assert m["passed"] is True
        assert m["max_abs_difference_over_peak_I"] < (2.0e-3 if name == "I" else 2.0e-5)
        if name in ("Q", "U", "V"):
            assert m["correlation"] > 0.999
    assert matched["unit_conversion"]["conversion_applied_to_hazel"] == pytest.approx(
        1e-3
    )
    assert matched["stokes_basis_mapping"]["not_silent"] is True
    assert payload["discrepancy_investigation"]["identified_causes"]
    assert payload["limitations"]
    assert any(
        "not physically equivalent" in text
        for text in payload["discrepancy_investigation"].values()
        if isinstance(text, str)
    )
