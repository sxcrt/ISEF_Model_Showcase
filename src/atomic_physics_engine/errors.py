"""Exception classes for the atomic data infrastructure."""

from __future__ import annotations


class AtomicDataError(Exception):
    """Base class for all atomic-data layer errors."""


class ProvenanceError(AtomicDataError):
    """Raised when a source file hash, allowlist entry or database check fails."""


class PathNotAllowedError(ProvenanceError):
    """Raised when a path is outside the explicit read-only ExoData allowlist."""


class ValidationError(AtomicDataError):
    """Raised when an atomic-data validation requirement fails."""


class MissingDataError(AtomicDataError):
    """Raised when a required parameter is explicitly MISSING or CONFLICTING."""


class UnitConversionError(AtomicDataError):
    """Raised for unsupported or incompatible unit conversions."""


class DuplicateRecordError(AtomicDataError):
    """Raised for duplicate atomic records when duplicates are not permitted."""


class ModelLoadError(AtomicDataError):
    """Raised when an exported model cannot be loaded or is malformed."""


class BackendError(AtomicDataError):
    """Base class for synthesis backend adapter errors."""


class BackendUnavailableError(BackendError):
    """Raised when the external synthesis backend cannot be reached or imported."""

    def __init__(self, message: str, *, details: dict | None = None):
        super().__init__(message)
        self.details = details or {}


class BackendConfigurationError(BackendError):
    """Raised when a backend request is invalid or uses unsupported settings."""


class BackendSynthesisError(BackendError):
    """Raised when the backend runs but the synthesis fails or is invalid."""

    def __init__(self, message: str, *, details: dict | None = None):
        super().__init__(message)
        self.details = details or {}


class PhysicsError(AtomicDataError):
    """Base class for radiation/alignment physics errors."""


class RadiationFieldError(PhysicsError):
    """Raised for invalid or inconsistent radiation-field input."""


class StatisticalEquilibriumError(PhysicsError):
    """Base class for statistical-equilibrium solver failures."""

    def __init__(self, message: str, *, details: dict | None = None):
        super().__init__(message)
        self.details = details or {}


class SingularSteadyStateError(StatisticalEquilibriumError):
    """Raised when the SEE linear system is singular or non-unique."""


class IllConditionedSystemError(StatisticalEquilibriumError):
    """Raised when the SEE linear system exceeds the condition-number limit."""


class UnphysicalSolutionError(StatisticalEquilibriumError):
    """Raised when a solved density matrix violates trace/Hermiticity/positivity."""


class AtomicAlignmentError(PhysicsError):
    """Raised for invalid atomic-alignment diagnostics or outputs."""


class MagneticPhysicsError(PhysicsError):
    """Base class for magnetic/collision stage Hanle/Zeeman/magnetic diagnostics errors."""


class WeakFieldApproximationError(MagneticPhysicsError):
    """Raised when weak-field Zeeman formulas are requested outside validity."""


class CollisionPhysicsError(PhysicsError):
    """Base class for magnetic/collision stage collisional-physics errors."""


class MissingCollisionDataError(CollisionPhysicsError):
    """Raised when collisions are enabled without explicitly supplied rates
    or with unacknowledged missing process coverage."""
