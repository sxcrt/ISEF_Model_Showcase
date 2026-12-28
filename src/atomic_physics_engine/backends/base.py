"""Backend-independent synthesis request schema and atomic-model metadata.

All physical inputs are represented explicitly and validated before being
handed to an external backend. Units are fixed and documented in field names:
wavelengths in nm (air frame for the HAZEL 2.0 backend), magnetic field in
Gauss, velocities in km/s, geometry in degrees.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from ..errors import BackendConfigurationError

# Static description of the helium model hardcoded in HAZEL 2.0
# (src/hazel/io_py.f90::read_model_file, identical to hazel/data/helium.atom).
# Values are reference metadata only; HAZEL itself builds this model internally.
HAZEL2_HELIUM_MODEL_ID = "hazel2_helium_5term_4line"
HAZEL2_HELIUM_TERMS = [
    {
        "hazel_term_index": 1,
        "label": "2^3S",
        "configuration": "1s2s",
        "L": 0,
        "S": 1.0,
        "J_values": [1.0],
        "relative_energies_cm": [0.0],
        "parity": "even",
    },
    {
        "hazel_term_index": 2,
        "label": "2^3P",
        "configuration": "1s2p",
        "L": 1,
        "S": 1.0,
        "J_values": [0.0, 1.0, 2.0],
        "relative_energies_cm": [0.0, -0.987913, -1.064340],
        "parity": "odd",
    },
    {
        "hazel_term_index": 3,
        "label": "3^3S",
        "configuration": "1s3s",
        "L": 0,
        "S": 1.0,
        "J_values": [1.0],
        "relative_energies_cm": [0.0],
        "parity": "even",
    },
    {
        "hazel_term_index": 4,
        "label": "3^3P",
        "configuration": "1s3p",
        "L": 1,
        "S": 1.0,
        "J_values": [0.0, 1.0, 2.0],
        "relative_energies_cm": [0.0, -0.270647, -0.292616],
        "parity": "odd",
    },
    {
        "hazel_term_index": 5,
        "label": "3^3D",
        "configuration": "1s3d",
        "L": 2,
        "S": 1.0,
        "J_values": [1.0, 2.0, 3.0],
        "relative_energies_cm": [0.0, -0.044187, -0.046722],
        "parity": "even",
    },
]
HAZEL2_HELIUM_TRANSITIONS = [
    {
        "hazel_line_index": 1,
        "line": "10830",
        "transition": "2^3S -> 2^3P",
        "lower_term": "2^3S",
        "upper_term": "2^3P",
        "A_ul_s": 1.022e7,
        "wavelength_A": 10829.0911,
        "wavelength_nm_air": 1082.90911,
    },
    {
        "hazel_line_index": 2,
        "line": "3888",
        "transition": "2^3S -> 3^3P",
        "lower_term": "2^3S",
        "upper_term": "3^3P",
        "A_ul_s": 9.478e6,
        "wavelength_A": 3888.6046,
        "wavelength_nm_air": 388.86046,
    },
    {
        "hazel_line_index": 3,
        "line": "7065",
        "transition": "2^3P -> 3^3S",
        "lower_term": "2^3P",
        "upper_term": "3^3S",
        "A_ul_s": 2.780e7,
        "wavelength_A": 7065.7085,
        "wavelength_nm_air": 706.57085,
    },
    {
        "hazel_line_index": 4,
        "line": "5876",
        "transition": "2^3P -> 3^3D",
        "lower_term": "2^3P",
        "upper_term": "3^3D",
        "A_ul_s": 7.060e7,
        "wavelength_A": 5875.9663,
        "wavelength_nm_air": 587.59663,
    },
]
HAZEL2_SUPPORTED_LINES = {
    item["line"]: item["hazel_line_index"] for item in HAZEL2_HELIUM_TRANSITIONS
}
SUPPORTED_ATOMIC_MODELS = {
    HAZEL2_HELIUM_MODEL_ID: {
        "identifier": HAZEL2_HELIUM_MODEL_ID,
        "description": (
            "HAZEL 2.0 internal 5-term / 4-line triplet helium multi-term model "
            "(2^3S, 2^3P, 3^3S, 3^3P, 3^3D); active line selected by the "
            "'line' field. Hardcoded in src/hazel/io_py.f90::read_model_file "
            "at commit 1638c35; hazel/data/helium.atom is not read by the Python path."
        ),
        "terms": HAZEL2_HELIUM_TERMS,
        "transitions": HAZEL2_HELIUM_TRANSITIONS,
        "supported_lines": list(HAZEL2_SUPPORTED_LINES),
        "model_source_files": {
            "hazel/data/helium.atom": "7783cee5046d5ef1b9e80850c0912ba505c4a13b9efdd749a48e4f5af73103bf",
            "src/hazel/io_py.f90": "37465ae5f0bd3ff7448fe263a5648a3c3c2ad596be038cc717680b8325c19de2",
        },
    }
}

DEFAULT_RADIATION_ASSUMPTIONS = {
    "model": "hazel_builtin_allen_solar_continuum_clv",
    "nbar_reduction": "boundary_intensity_ratio",
    "omega_reduction_factor": 1.0,
    "j10_net_circular_polarization": 0.0,
    "stimulated_emission": True,
    "atomic_polarization": True,
    "depolarizing_collisions": False,
    "magneto_optical_terms": True,
}


def _require_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BackendConfigurationError(
            f"{name} must be a finite number, got {value!r}"
        )
    out = float(value)
    if not math.isfinite(out):
        raise BackendConfigurationError(f"{name} must be finite, got {value!r}")
    return out


def _require_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BackendConfigurationError(f"{name} must be an integer, got {value!r}")
    return int(value)


@dataclass(frozen=True)
class WavelengthGrid:
    start_nm: float = 1082.6
    stop_nm: float = 1083.3
    n_points: int = 301
    frame: str = "air"

    def validate(self) -> None:
        start = _require_float("wavelength_grid.start_nm", self.start_nm)
        stop = _require_float("wavelength_grid.stop_nm", self.stop_nm)
        n = _require_int("wavelength_grid.n_points", self.n_points)
        if stop <= start:
            raise BackendConfigurationError(
                f"wavelength grid stop_nm ({stop}) must be greater than start_nm ({start})"
            )
        if n < 2:
            raise BackendConfigurationError("wavelength grid needs at least 2 points")
        if n > 50000:
            raise BackendConfigurationError(
                "wavelength grid n_points is unreasonably large"
            )
        if self.frame != "air":
            raise BackendConfigurationError(
                "HAZEL 2.0 chromosphere wavelengths are air wavelengths in its "
                "internal atomic model; only frame='air' is accepted by this adapter "
                "(no implicit air/vacuum conversion)."
            )

    def values_nm(self):
        import numpy as np

        return np.linspace(
            float(self.start_nm), float(self.stop_nm), int(self.n_points)
        )


@dataclass(frozen=True)
class ChromosphereSlab:
    height_arcsec: float = 3.0
    tau: float = 1.0
    bulk_velocity_km_s: float = 0.0
    doppler_width_km_s: float = 8.0
    beta: float = 1.0
    damping_a: float = 0.0
    filling_factor: float = 1.0

    def validate(self) -> None:
        h = _require_float("atmosphere.height_arcsec", self.height_arcsec)
        tau = _require_float("atmosphere.tau", self.tau)
        _require_float("atmosphere.bulk_velocity_km_s", self.bulk_velocity_km_s)
        dv = _require_float("atmosphere.doppler_width_km_s", self.doppler_width_km_s)
        beta = _require_float("atmosphere.beta", self.beta)
        a = _require_float("atmosphere.damping_a", self.damping_a)
        ff = _require_float("atmosphere.filling_factor", self.filling_factor)
        if h <= 0.0:
            raise BackendConfigurationError(
                "atmosphere.height_arcsec must be > 0; negative apparent-height "
                "special mode in HAZEL is intentionally not exposed by this adapter"
            )
        if tau <= 0.0:
            raise BackendConfigurationError("atmosphere.tau must be > 0")
        if dv <= 0.0:
            raise BackendConfigurationError("atmosphere.doppler_width_km_s must be > 0")
        if beta <= 0.0:
            raise BackendConfigurationError("atmosphere.beta must be > 0")
        if a < 0.0:
            raise BackendConfigurationError(
                "atmosphere.damping_a must be >= 0; HAZEL's negative-value "
                "automatic natural-broadening switch is not exposed by this adapter"
            )
        if not (0.0 < ff <= 1.0):
            raise BackendConfigurationError(
                "atmosphere.filling_factor must satisfy 0 < ff <= 1"
            )


@dataclass(frozen=True)
class MagneticField:
    bx_g: float = 0.0
    by_g: float = 0.0
    bz_g: float = 0.0
    reference_frame: str = "vertical"

    def validate(self) -> None:
        _require_float("magnetic_field.bx_g", self.bx_g)
        _require_float("magnetic_field.by_g", self.by_g)
        _require_float("magnetic_field.bz_g", self.bz_g)
        if self.reference_frame not in {"vertical", "line-of-sight"}:
            raise BackendConfigurationError(
                "magnetic_field.reference_frame must be 'vertical' or 'line-of-sight'"
            )

    @property
    def magnitude_g(self) -> float:
        return math.sqrt(
            float(self.bx_g) ** 2 + float(self.by_g) ** 2 + float(self.bz_g) ** 2
        )

    @property
    def theta_b_deg(self) -> float:
        b = self.magnitude_g
        if b == 0.0:
            return 0.0
        return math.degrees(math.acos(max(-1.0, min(1.0, float(self.bz_g) / b))))

    @property
    def phi_b_deg(self) -> float:
        return math.degrees(math.atan2(float(self.by_g), float(self.bx_g)))


@dataclass(frozen=True)
class LineOfSight:
    theta_deg: float = 60.0
    chi_deg: float = 0.0
    gamma_deg: float = 90.0

    def validate(self) -> None:
        theta = _require_float("line_of_sight.theta_deg", self.theta_deg)
        _require_float("line_of_sight.chi_deg", self.chi_deg)
        _require_float("line_of_sight.gamma_deg", self.gamma_deg)
        if not (0.0 <= theta < 90.0):
            raise BackendConfigurationError(
                "line_of_sight.theta_deg must satisfy 0 <= theta < 90. HAZEL's "
                "chromosphere path scales the boundary by i0_allen(mu) and "
                "degenerates at exact theta=90 (mu=0); exact limb is not exposed."
            )

    @property
    def mu(self) -> float:
        return math.cos(math.radians(float(self.theta_deg)))


@dataclass(frozen=True)
class BoundaryCondition:
    i: float = 1.0
    q: float = 0.0
    u: float = 0.0
    v: float = 0.0

    def validate(self) -> None:
        for name in ("i", "q", "u", "v"):
            _require_float(f"boundary_condition.{name}", getattr(self, name))
        if self.i < 0.0:
            raise BackendConfigurationError("boundary_condition.i must be >= 0")

    def as_hazel_vector(self) -> list[float]:
        return [float(self.i), float(self.q), float(self.u), float(self.v)]


@dataclass(frozen=True)
class RadiationAssumptions:
    model: str = DEFAULT_RADIATION_ASSUMPTIONS["model"]
    nbar_reduction: str = DEFAULT_RADIATION_ASSUMPTIONS["nbar_reduction"]
    omega_reduction_factor: float = DEFAULT_RADIATION_ASSUMPTIONS[
        "omega_reduction_factor"
    ]
    j10_net_circular_polarization: float = DEFAULT_RADIATION_ASSUMPTIONS[
        "j10_net_circular_polarization"
    ]
    stimulated_emission: bool = DEFAULT_RADIATION_ASSUMPTIONS["stimulated_emission"]
    atomic_polarization: bool = DEFAULT_RADIATION_ASSUMPTIONS["atomic_polarization"]
    depolarizing_collisions: bool = DEFAULT_RADIATION_ASSUMPTIONS[
        "depolarizing_collisions"
    ]
    magneto_optical_terms: bool = DEFAULT_RADIATION_ASSUMPTIONS["magneto_optical_terms"]

    def validate(self) -> None:
        actual = asdict(self)
        for key, expected in DEFAULT_RADIATION_ASSUMPTIONS.items():
            if actual[key] != expected:
                raise BackendConfigurationError(
                    "HAZEL 2.0 public chromosphere API does not expose "
                    f"radiation assumption '{key}' (fixed internally to {expected!r}); "
                    "arbitrary external radiation tensors require an extension. "
                    f"Requested: {actual[key]!r}"
                )


@dataclass(frozen=True)
class NumericalSettings:
    working_mode: str = "synthesis"
    verbose: int = 0

    def validate(self) -> None:
        if self.working_mode != "synthesis":
            raise BackendConfigurationError(
                "this adapter supports HAZEL synthesis mode only (no inversions)"
            )
        verbose = _require_int("numerical.verbose", self.verbose)
        if not (0 <= verbose <= 3):
            raise BackendConfigurationError(
                "numerical.verbose must be an integer in [0, 3]"
            )


def _section_from_dict(section: Any, name: str) -> dict[str, Any]:
    if not isinstance(section, dict):
        raise BackendConfigurationError(
            f"request section '{name}' must be a JSON object"
        )
    return section


def _pick(cls, data: dict[str, Any], section: str):
    allowed = {f.name for f in cls.__dataclass_fields__.values()}
    unknown = set(data) - allowed
    if unknown:
        raise BackendConfigurationError(
            f"unknown fields in '{section}': {sorted(unknown)}"
        )
    return cls(**data)


@dataclass(frozen=True)
class SynthesisRequest:
    atomic_model: str = HAZEL2_HELIUM_MODEL_ID
    line: str = "10830"
    wavelength_grid: WavelengthGrid = None  # type: ignore[assignment]
    atmosphere: ChromosphereSlab = None  # type: ignore[assignment]
    magnetic_field: MagneticField = None  # type: ignore[assignment]
    line_of_sight: LineOfSight = None  # type: ignore[assignment]
    boundary_condition: BoundaryCondition = None  # type: ignore[assignment]
    radiation: RadiationAssumptions = None  # type: ignore[assignment]
    numerical: NumericalSettings = None  # type: ignore[assignment]

    def __post_init__(self):
        if self.wavelength_grid is None:
            object.__setattr__(self, "wavelength_grid", WavelengthGrid())
        if self.atmosphere is None:
            object.__setattr__(self, "atmosphere", ChromosphereSlab())
        if self.magnetic_field is None:
            object.__setattr__(self, "magnetic_field", MagneticField())
        if self.line_of_sight is None:
            object.__setattr__(self, "line_of_sight", LineOfSight())
        if self.boundary_condition is None:
            object.__setattr__(self, "boundary_condition", BoundaryCondition())
        if self.radiation is None:
            object.__setattr__(self, "radiation", RadiationAssumptions())
        if self.numerical is None:
            object.__setattr__(self, "numerical", NumericalSettings())

    def validate(self) -> None:
        if self.atomic_model not in SUPPORTED_ATOMIC_MODELS:
            raise BackendConfigurationError(
                f"unsupported atomic_model {self.atomic_model!r}; supported: "
                f"{sorted(SUPPORTED_ATOMIC_MODELS)}"
            )
        if str(self.line) not in HAZEL2_SUPPORTED_LINES:
            raise BackendConfigurationError(
                f"unsupported HAZEL line {self.line!r}; supported: "
                f"{sorted(HAZEL2_SUPPORTED_LINES)}"
            )
        self.wavelength_grid.validate()
        self.atmosphere.validate()
        self.magnetic_field.validate()
        self.line_of_sight.validate()
        self.boundary_condition.validate()
        self.radiation.validate()
        self.numerical.validate()

    def to_dict(self) -> dict[str, Any]:
        return {
            "atomic_model": self.atomic_model,
            "line": str(self.line),
            "wavelength_grid": asdict(self.wavelength_grid),
            "atmosphere": asdict(self.atmosphere),
            "magnetic_field": asdict(self.magnetic_field),
            "line_of_sight": asdict(self.line_of_sight),
            "boundary_condition": asdict(self.boundary_condition),
            "radiation": asdict(self.radiation),
            "numerical": asdict(self.numerical),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SynthesisRequest":
        if not isinstance(data, dict):
            raise BackendConfigurationError("request must be a JSON object")
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        unknown = set(data) - allowed
        if unknown:
            raise BackendConfigurationError(
                f"unknown request fields: {sorted(unknown)}"
            )
        kwargs: dict[str, Any] = {}
        if "atomic_model" in data:
            kwargs["atomic_model"] = str(data["atomic_model"])
        if "line" in data:
            kwargs["line"] = str(data["line"])
        mapping = {
            "wavelength_grid": WavelengthGrid,
            "atmosphere": ChromosphereSlab,
            "magnetic_field": MagneticField,
            "line_of_sight": LineOfSight,
            "boundary_condition": BoundaryCondition,
            "radiation": RadiationAssumptions,
            "numerical": NumericalSettings,
        }
        for key, klass in mapping.items():
            if key in data:
                section = _section_from_dict(data[key], key)
                kwargs[key] = _pick(klass, section, key)
        request = cls(**kwargs)
        request.validate()
        return request


def atomic_model_metadata(atomic_model: str) -> dict[str, Any]:
    if atomic_model not in SUPPORTED_ATOMIC_MODELS:
        raise BackendConfigurationError(f"unsupported atomic_model {atomic_model!r}")
    meta = SUPPORTED_ATOMIC_MODELS[atomic_model]
    return {
        "identifier": meta["identifier"],
        "description": meta["description"],
        "model_type": "HAZEL 2.0 built-in multi-term helium atom",
        "terms": meta["terms"],
        "transitions": meta["transitions"],
        "supported_lines": meta["supported_lines"],
        "source_reference": (
            "aasensio/hazel2 commit 1638c35; hardcoded in "
            "src/hazel/io_py.f90::read_model_file; hazel/data/helium.atom is "
            "identical but not read by the Python path"
        ),
        "hazel_atom_read_by_python_path": False,
        "model_source_files": meta["model_source_files"],
        "relation_to_our_atomic_data_registry": (
            "Separate backend-internal HAZEL model (5 terms, 4 lines, HAZEL A and "
            "air wavelengths). It is NOT our M2-A NIST two-term helium model "
            "(he_i_10830_m2a_nist); use it as a reference benchmark, not as the "
            "authoritative atomic data source."
        ),
    }
