"""Read-only ExoData access with explicit file allowlist and SHA-256 checks.

No ExoData file is ever opened for writing. The SQLite database is opened
exclusively with URI mode=ro and `PRAGMA query_only=ON`.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import PathNotAllowedError, ProvenanceError

# Registered ExoData-derived and HAZEL reference files bundled with the
# showcase. Hashes are the verified ExoData `files.sha256` values from the
# 2026-12-23 derived reference set. Raw NIST SRD snapshots (file ids 165 and
# 174) are deliberately excluded because their redistribution terms require
# prior permission; the selected NIST-derived values remain in the packaged
# model with attribution.
ALLOWED_EXODATA_FILES: dict[str, dict[str, Any]] = {
    "data/derived/magnetic_foundation/he_i_10830_atomic_parameters_2026-12-23.csv": {
        "file_id": 999,
        "sha256": "5773743863ff0fff08e0ba55e5e04276367505c7407eade48f43746018d097cf",
        "size_bytes": 1513,
        "format": "csv",
        "role": "ExoData derived He I 10830 triplet table (cross-check only)",
        "reference": "ExoData derived magnetic_foundation table, 2026-12-23",
        "url": None,
    },
    "data/derived/magnetic_foundation/atomic_parameters_verified_2026-12-23.csv": {
        "file_id": 997,
        "sha256": "246f0b78cea9ca230360f0899792f11672ca3c2ea22ebc00d0cf6c28dc84603f",
        "size_bytes": 36970,
        "format": "csv",
        "role": "ExoData verified priority atomic table (cross-check only for He I rows)",
        "reference": "ExoData derived magnetic_foundation table, 2026-12-23",
        "url": None,
    },
    "data/derived/magnetic_foundation/collision_depolarization_parameters_2026-12-23.csv": {
        "file_id": 1001,
        "sha256": "1d3372b026f6ef28b737ebbbaaacc116ce34c7ddb7c17c5169661986c58ddc5d",
        "size_bytes": 4245,
        "format": "csv",
        "role": "ExoData sparse collision/depolarization parameters and explicit gaps",
        "reference": "ExoData derived magnetic_foundation table, 2026-12-23",
        "url": None,
    },
    "data/derived/magnetic_foundation/collision_depolarization_notes.md": {
        "file_id": 1002,
        "sha256": "b920cdb6f05cb64f666678e2e5f72b8a371ef8dd51e96577eed434019601b407",
        "size_bytes": 1272,
        "format": "md",
        "role": "ExoData collision/depolarization provenance notes",
        "reference": "ExoData derived magnetic_foundation notes, 2026-12-23",
        "url": None,
    },
    "data/derived/magnetic_foundation/he_i_10830_hanle_zeeman_regimes.json": {
        "file_id": 1000,
        "sha256": "ced0bf55520995841af86ad5b26fdd14d2cadce3d92893ce45ab7b9404be8d80",
        "size_bytes": 981,
        "format": "json",
        "role": "ExoData derived Hanle/Zeeman regime notes (context only)",
        "reference": "ExoData derived magnetic_foundation table, 2026-12-23",
        "url": None,
    },
    "data/raw/GitHub/HAZEL2/hazel2-1638c35f2844ae26e95d51c3a18aeab7bc1c65d8/hazel/data/helium.atom": {
        "file_id": 694,
        "sha256": "7783cee5046d5ef1b9e80850c0912ba505c4a13b9efdd749a48e4f5af73103bf",
        "size_bytes": 726,
        "format": "atom",
        "role": "Pristine HAZEL 2.0 helium atom reference file (read-only)",
        "reference": "HAZEL 2.0 commit 1638c35f2844ae26e95d51c3a18aeab7bc1c65d8 (MIT)",
        "url": "https://github.com/aasensio/hazel2",
    },
    "data/raw/GitHub/HAZEL2/hazel2-1638c35f2844ae26e95d51c3a18aeab7bc1c65d8/src/hazel/io_py.f90": {
        "file_id": 748,
        "sha256": "37465ae5f0bd3ff7448fe263a5648a3c3c2ad596be038cc717680b8325c19de2",
        "size_bytes": 19020,
        "format": "f90",
        "role": "HAZEL 2.0 Python binding source (read-only; documents hardcoded model)",
        "reference": "HAZEL 2.0 commit 1638c35f2844ae26e95d51c3a18aeab7bc1c65d8 (MIT)",
        "url": "https://github.com/aasensio/hazel2",
    },
}


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Provenance:
    source_key: str
    source_type: str
    reference: str
    file_id: int | None = None
    relative_path: str | None = None
    sha256: str | None = None
    url: str | None = None
    retrieved_at: str | None = None
    database: str | None = None
    notes: str | None = None
    method: str | None = None
    depends_on: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "source_key": self.source_key,
            "source_type": self.source_type,
            "reference": self.reference,
            "file_id": self.file_id,
            "relative_path": self.relative_path,
            "sha256": self.sha256,
            "url": self.url,
            "retrieved_at": self.retrieved_at,
            "database": self.database,
            "notes": self.notes,
            "method": self.method,
            "depends_on": list(self.depends_on),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Provenance":
        return cls(**{k: d.get(k) for k in cls.__dataclass_fields__})


def default_exodata_root() -> Path:
    """Default ExoData root: bundled read-only reference subset when present.

    The showcase bundles the small SHA-256-verified ExoData reference files used
    by the atomic/collision data layer under ``reference_data/ExoData``. If that
    subset is absent, the original workspace-relative ``ExoData`` path is used.
    """
    # src/atomic_physics_engine/provenance.py -> parents[2] = repository root
    bundled = Path(__file__).resolve().parents[2] / "reference_data" / "ExoData"
    if bundled.is_dir():
        return bundled
    # src/atomic_physics_engine/provenance.py -> parents[3] = workspace root
    return Path(__file__).resolve().parents[3] / "ExoData"


class ExoDataAccess:
    """Read-only access to selected, SHA-256-verified ExoData files and SQLite."""

    def __init__(self, root: Path | str | None = None, verify: bool = True):
        self.root = (
            Path(root).resolve()
            if root is not None
            else default_exodata_root().resolve()
        )
        if not self.root.is_dir():
            raise ProvenanceError(f"ExoData root does not exist: {self.root}")
        self.db_relative_path = "data/database/exodata.sqlite"
        self.db_path = (self.root / self.db_relative_path).resolve()
        if not self.db_path.is_relative_to(self.root):
            raise PathNotAllowedError("ExoData database path escapes root")
        self._verified: dict[str, Provenance] = {}
        self.verify = verify
        if verify:
            for rel in ALLOWED_EXODATA_FILES:
                self.verify_file(rel)

    def _allowed_entry(self, relative_path: str) -> dict[str, Any]:
        rel = str(relative_path).replace("\\", "/")
        if rel not in ALLOWED_EXODATA_FILES:
            raise PathNotAllowedError(
                f"Path is not on the explicit ExoData allowlist: {relative_path!r}"
            )
        return ALLOWED_EXODATA_FILES[rel]

    def resolve_allowed(self, relative_path: str) -> Path:
        rel = str(relative_path).replace("\\", "/")
        self._allowed_entry(rel)
        path = (self.root / rel).resolve()
        try:
            path.relative_to(self.root)
        except ValueError as exc:
            raise PathNotAllowedError(
                f"Allowlisted path resolves outside ExoData root: {relative_path!r}"
            ) from exc
        if not path.is_file():
            raise ProvenanceError(f"Allowlisted ExoData file missing: {path}")
        return path

    def _db_row_for_file(self, file_id: int) -> dict | None:
        if not self.db_path.is_file():
            return None
        con = sqlite3.connect(f"file:{self.db_path.as_posix()}?mode=ro", uri=True)
        try:
            con.row_factory = sqlite3.Row
            cur = con.execute(
                "SELECT id, local_path, sha256, size_bytes FROM files WHERE id=?",
                (file_id,),
            )
            row = cur.fetchone()
            return dict(row) if row is not None else None
        finally:
            con.close()

    def verify_file(self, relative_path: str) -> Provenance:
        rel = str(relative_path).replace("\\", "/")
        info = self._allowed_entry(rel)
        path = self.resolve_allowed(rel)
        actual_hash = sha256_file(path)
        if actual_hash != info["sha256"]:
            raise ProvenanceError(
                f"SHA-256 mismatch for {rel}: actual {actual_hash}, expected {info['sha256']}"
            )
        size = path.stat().st_size
        if size != info["size_bytes"]:
            raise ProvenanceError(
                f"Size mismatch for {rel}: actual {size}, expected {info['size_bytes']}"
            )
        db_row = self._db_row_for_file(info["file_id"])
        if db_row is not None:
            if db_row["local_path"] != rel:
                raise ProvenanceError(
                    f"DB path mismatch for file id {info['file_id']}: {db_row['local_path']}"
                )
            if db_row["sha256"] != actual_hash:
                raise ProvenanceError(
                    f"DB SHA-256 mismatch for file id {info['file_id']}"
                )
        prov = Provenance(
            source_key=f"exodata_file_{info['file_id']}",
            source_type=f"exodata_{info['format']}",
            reference=info["reference"],
            file_id=info["file_id"],
            relative_path=rel,
            sha256=actual_hash,
            url=info.get("url"),
            retrieved_at=None,
            database="data/database/exodata.sqlite (read-only metadata check)",
            notes=info["role"],
        )
        self._verified[rel] = prov
        return prov

    def read_text(self, relative_path: str, encoding: str = "utf-8") -> str:
        prov = (
            self.verify_file(relative_path)
            if self.verify
            else self._verified.get(relative_path)
        )
        if prov is None:
            prov = self.verify_file(relative_path)
        return self.resolve_allowed(relative_path).read_text(encoding=encoding)

    def read_bytes(self, relative_path: str) -> bytes:
        self.verify_file(relative_path)
        return self.resolve_allowed(relative_path).read_bytes()

    def verified_provenance(self, relative_path: str) -> Provenance:
        rel = str(relative_path).replace("\\", "/")
        if rel not in self._verified:
            return self.verify_file(rel)
        return self._verified[rel]

    def all_verified_provenance(self) -> list[Provenance]:
        return [
            self._verified[rel]
            for rel in ALLOWED_EXODATA_FILES
            if rel in self._verified
        ]

    def query_db(self, sql: str, params: tuple = ()) -> list[dict]:
        """Run a SELECT/PRAGMA query against ExoData SQLite in read-only mode."""
        if not self.db_path.is_file():
            raise ProvenanceError(f"ExoData database not found: {self.db_path}")
        con = sqlite3.connect(f"file:{self.db_path.as_posix()}?mode=ro", uri=True)
        try:
            con.row_factory = sqlite3.Row
            con.execute("PRAGMA query_only=ON")
            cur = con.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]
        finally:
            con.close()

    def read_json(self, relative_path: str) -> Any:
        return json.loads(self.read_text(relative_path))
