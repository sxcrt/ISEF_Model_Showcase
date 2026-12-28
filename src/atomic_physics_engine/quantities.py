"""Quality statuses, parameter records and validation report structures."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .errors import MissingDataError

QUALITY_STATUSES = ("VERIFIED", "DERIVED", "APPROXIMATED", "MISSING", "CONFLICTING")


class QualityStatus(str, Enum):
    VERIFIED = "VERIFIED"
    DERIVED = "DERIVED"
    APPROXIMATED = "APPROXIMATED"
    MISSING = "MISSING"
    CONFLICTING = "CONFLICTING"


def status_value(status: QualityStatus | str) -> str:
    if isinstance(status, QualityStatus):
        return status.value
    value = str(status).upper()
    if value not in QUALITY_STATUSES:
        raise ValueError(f"Unknown quality status: {status!r}")
    return value


def _values_equal(
    a: Any, b: Any, rel_tol: float = 1e-12, abs_tol: float = 1e-15
) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if a == b:
            return True
        return abs(a - b) <= max(abs_tol, rel_tol * max(abs(a), abs(b)))
    if isinstance(a, str) or isinstance(b, str):
        return str(a) == str(b)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(
            _values_equal(x, y, rel_tol, abs_tol) for x, y in zip(a, b)
        )
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(
            _values_equal(a[k], b[k], rel_tol, abs_tol) for k in a
        )
    return a == b


@dataclass
class ValidationIssue:
    code: str
    severity: str  # "error", "warning", "info"
    message: str
    object_type: str | None = None
    object_id: str | None = None

    def to_dict(self) -> dict:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "object_type": self.object_type,
            "object_id": self.object_id,
        }


@dataclass
class ValidationReport:
    issues: list[ValidationIssue] = field(default_factory=list)

    def add(
        self,
        code: str,
        severity: str,
        message: str,
        object_type: str | None = None,
        object_id: str | None = None,
    ) -> None:
        self.issues.append(
            ValidationIssue(
                code=code,
                severity=severity,
                message=message,
                object_type=object_type,
                object_id=object_id,
            )
        )

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0

    def codes(self, severity: str | None = None) -> list[str]:
        return [
            i.code for i in self.issues if severity is None or i.severity == severity
        ]

    def to_dict(self) -> dict:
        counts = {
            "error": len([i for i in self.issues if i.severity == "error"]),
            "warning": len([i for i in self.issues if i.severity == "warning"]),
            "info": len([i for i in self.issues if i.severity == "info"]),
        }
        return {
            "ok": self.ok,
            "counts": counts,
            "issues": [i.to_dict() for i in self.issues],
        }

    def raise_for_errors(self) -> None:
        if self.errors:
            msgs = "; ".join(f"{i.code}: {i.message}" for i in self.errors[:5])
            raise ValueError(
                f"Validation failed with {len(self.errors)} error(s): {msgs}"
            )


@dataclass
class ParameterRecord:
    """A single atomic/collision/derived parameter with full provenance."""

    name: str
    value: Any
    unit: str
    status: QualityStatus | str
    source_key: str
    provenance: dict
    target: str | None = None
    category: str = "atomic"
    uncertainty: Any = None
    uncertainty_unit: str | None = None
    uncertainty_status: QualityStatus | str = QualityStatus.MISSING
    uncertainty_note: str | None = None
    method: str | None = None
    depends_on: list[str] = field(default_factory=list)
    quality_note: str | None = None
    required_for: list[str] = field(default_factory=list)
    missing_exactly: str | None = None
    derivable: str | None = None
    candidate_source: str | None = None
    justified_approximation: str | None = None
    impact: str | None = None
    conflicts: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.status = QualityStatus(status_value(self.status))
        self.uncertainty_status = QualityStatus(status_value(self.uncertainty_status))
        if self.status == QualityStatus.MISSING and self.value is not None:
            raise ValueError(
                f"Parameter {self.name!r} has status MISSING but a non-None value; "
                "missing data must never be filled with invented values"
            )

    @property
    def is_missing(self) -> bool:
        return self.status == QualityStatus.MISSING

    @property
    def is_conflicting(self) -> bool:
        return self.status == QualityStatus.CONFLICTING or bool(self.conflicts)

    def essence(self) -> dict:
        return {
            "value": self.value,
            "unit": self.unit,
            "status": self.status.value,
            "uncertainty": self.uncertainty,
            "uncertainty_unit": self.uncertainty_unit,
        }

    def differs_from(self, other: "ParameterRecord") -> bool:
        if self.unit != other.unit:
            return True
        return not _values_equal(self.value, other.value)

    def require_value(self) -> Any:
        if self.status == QualityStatus.MISSING or self.value is None:
            raise MissingDataError(
                f"Required parameter {self.name!r} is MISSING: {self.missing_exactly or self.quality_note}"
            )
        if self.status == QualityStatus.CONFLICTING:
            raise MissingDataError(
                f"Required parameter {self.name!r} is CONFLICTING and cannot be used silently"
            )
        return self.value

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "status": self.status.value,
            "source_key": self.source_key,
            "provenance": self.provenance,
            "target": self.target,
            "category": self.category,
            "uncertainty": self.uncertainty,
            "uncertainty_unit": self.uncertainty_unit,
            "uncertainty_status": self.uncertainty_status.value,
            "uncertainty_note": self.uncertainty_note,
            "method": self.method,
            "depends_on": list(self.depends_on),
            "quality_note": self.quality_note,
            "required_for": list(self.required_for),
            "missing_exactly": self.missing_exactly,
            "derivable": self.derivable,
            "candidate_source": self.candidate_source,
            "justified_approximation": self.justified_approximation,
            "impact": self.impact,
            "conflicts": list(self.conflicts),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ParameterRecord":
        fields = cls.__dataclass_fields__
        return cls(**{k: d.get(k) for k in fields if k in d})
