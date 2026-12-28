"""Replaceable synthesis-backend adapters (ISEF engine HAZEL backend adapter).

The HAZEL 2.0 adapter is deliberately isolated from the atomic data registry
and from any future in-house physics solver.
"""

from .base import (
    HAZEL2_HELIUM_MODEL_ID,
    HAZEL2_SUPPORTED_LINES,
    BoundaryCondition,
    ChromosphereSlab,
    LineOfSight,
    MagneticField,
    NumericalSettings,
    RadiationAssumptions,
    SynthesisRequest,
    WavelengthGrid,
    atomic_model_metadata,
)
from .hazel2 import (
    ADAPTER_IDENTIFIER,
    ADAPTER_VERSION,
    EXPECTED_SOURCE_COMMIT,
    Hazel2WSLBackend,
    load_hazel_backend,
    windows_to_wsl_path,
)

__all__ = [
    "ADAPTER_IDENTIFIER",
    "ADAPTER_VERSION",
    "BoundaryCondition",
    "ChromosphereSlab",
    "EXPECTED_SOURCE_COMMIT",
    "HAZEL2_HELIUM_MODEL_ID",
    "HAZEL2_SUPPORTED_LINES",
    "Hazel2WSLBackend",
    "LineOfSight",
    "MagneticField",
    "NumericalSettings",
    "RadiationAssumptions",
    "SynthesisRequest",
    "WavelengthGrid",
    "atomic_model_metadata",
    "load_hazel_backend",
    "windows_to_wsl_path",
]
