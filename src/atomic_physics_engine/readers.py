"""Readers for verified ExoData atomic data files and SQLite (read-only)."""

from __future__ import annotations

import csv
import io
import math
from fractions import Fraction
from typing import Any

from .provenance import ExoDataAccess

NIST_HE_I_10830_REL = (
    "data/atomic/NIST/nist_He_I_10823.90-10836.03A_20261223T084852Z.csv"
)
NIST_HE_I_LEVELS_HTML_REL = "data/atomic/NIST/nist_levels_He_I_20261223T084903Z.html"
DERIVED_HE_I_10830_REL = (
    "data/derived/magnetic_foundation/he_i_10830_atomic_parameters_2026-12-23.csv"
)
DERIVED_VERIFIED_REL = (
    "data/derived/magnetic_foundation/atomic_parameters_verified_2026-12-23.csv"
)
COLLISION_TABLE_REL = "data/derived/magnetic_foundation/collision_depolarization_parameters_2026-12-23.csv"
COLLISION_NOTES_REL = (
    "data/derived/magnetic_foundation/collision_depolarization_notes.md"
)
REGIMES_REL = "data/derived/magnetic_foundation/he_i_10830_hanle_zeeman_regimes.json"
HAZEL_ATOM_REL = (
    "data/raw/GitHub/HAZEL2/hazel2-1638c35f2844ae26e95d51c3a18aeab7bc1c65d8/"
    "hazel/data/helium.atom"
)
HAZEL_IO_PY_REL = (
    "data/raw/GitHub/HAZEL2/hazel2-1638c35f2844ae26e95d51c3a18aeab7bc1c65d8/"
    "src/hazel/io_py.f90"
)


def clean_excel_guard_field(value: str) -> str:
    """Decode NIST CSV fields protected with Excel `="..."` quoting."""
    s = (value or "").strip()
    if s.startswith('="') and s.endswith('"') and len(s) >= 3:
        s = s[2:-1].replace('""', '"')
    return s.strip()


def _strip_brackets_float(s: str) -> float:
    s = s.strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1].strip()
    s = s.replace(" ", "")
    return float(s)


def parse_j_text(s: str) -> float:
    s = str(s).strip()
    if not s:
        raise ValueError("Empty J value")
    if "/" in s:
        return float(Fraction(s))
    return float(s)


def parse_nist_he_i_10830_csv(text: str) -> list[dict[str, Any]]:
    """Parse the NIST ASD He I 10830 triplet CSV directly from its raw text."""
    reader = csv.reader(io.StringIO(text))
    rows = list(reader)
    if not rows:
        raise ValueError("Empty NIST CSV")
    header = [h.strip() for h in rows[0]]
    # Drop trailing empty header column if present
    while header and header[-1] == "":
        header.pop()
    records = []
    for raw_row in rows[1:]:
        if not raw_row or all(not c.strip() for c in raw_row):
            continue
        raw_row = raw_row[: len(header)]
        cleaned = {}
        for key, cell in zip(header, raw_row):
            cleaned[key] = clean_excel_guard_field(cell)
        # Preserve original raw cells as well
        raw_cells = {key: cell for key, cell in zip(header, raw_row)}
        obs_raw = cleaned.get("obs_wl(A)", "")
        ritz_wn_A = float(cleaned["ritz_wn(A)"])
        unc_ritz_wn_A = float(cleaned["unc_ritz_wn"])
        Ei = _strip_brackets_float(cleaned["Ei(cm-1)"])
        Ek = _strip_brackets_float(cleaned["Ek(cm-1)"])
        J_i = parse_j_text(cleaned["J_i"])
        J_k = parse_j_text(cleaned["J_k"])
        Aki = float(cleaned["Aki(s^-1)"])
        fik = float(cleaned["fik"])
        g_i = int(float(cleaned["g_i"]))
        g_k = int(float(cleaned["g_k"]))
        # NIST `ritz_wn(A)` is the Ritz wavenumber in inverse angstrom with the
        # NIST sign convention Ei - Ek (negative for absorption). Wavelength in
        # angstrom is 1/|sigma|; nm is 0.1/|sigma|.
        sigma = abs(ritz_wn_A)
        if sigma <= 0:
            raise ValueError("NIST ritz_wn(A) must be non-zero")
        wl_vac_nm_from_ritz = 0.1 / sigma
        wl_unc_nm_from_ritz = 0.1 * abs(unc_ritz_wn_A) / (sigma * sigma)
        delta_cm = Ek - Ei
        if delta_cm <= 0:
            raise ValueError(f"NIST upper energy not above lower: Ei={Ei}, Ek={Ek}")
        wl_vac_nm_from_energy = 1.0e7 / delta_cm
        records.append(
            {
                "species": "He I",
                "element": "He",
                "ionization_stage": 0,
                "isotope": "4He",
                "lower_config_raw": cleaned.get("conf_i", ""),
                "lower_term_raw": cleaned.get("term_i", ""),
                "lower_J": J_i,
                "lower_J_text": cleaned.get("J_i", ""),
                "upper_config_raw": cleaned.get("conf_k", ""),
                "upper_term_raw": cleaned.get("term_k", ""),
                "upper_J": J_k,
                "upper_J_text": cleaned.get("J_k", ""),
                "lower_energy_cm": Ei,
                "upper_energy_cm": Ek,
                "g_lower": g_i,
                "g_upper": g_k,
                "A_ul_s": Aki,
                "f_lu": fik,
                "accuracy_code": cleaned.get("Acc") or None,
                "intensity_text": cleaned.get("intens") or None,
                "tp_ref": cleaned.get("tp_ref") or None,
                "line_ref": cleaned.get("line_ref") or None,
                "transition_type": cleaned.get("Type") or None,
                "observed_wavelength_field_raw": obs_raw,
                "observed_wavelength_nm": None
                if obs_raw == ""
                else float(obs_raw) / 10.0,
                "nist_ritz_wn_A_field_raw": ritz_wn_A,
                "nist_unc_ritz_wn_A_field_raw": unc_ritz_wn_A,
                "wavelength_vac_nm_from_ritz_nm_field": wl_vac_nm_from_ritz,
                "wavelength_unc_nm_from_ritz_nm_field": wl_unc_nm_from_ritz,
                "wavelength_vac_nm_from_energy_cm": wl_vac_nm_from_energy,
                "energy_wavelength_relative_difference": abs(
                    wl_vac_nm_from_ritz - wl_vac_nm_from_energy
                )
                / wl_vac_nm_from_energy,
                "wavelength_kind": "ritz" if obs_raw == "" else "observed",
                "cleaned_fields": cleaned,
                "raw_fields": raw_cells,
            }
        )
    return records


def parse_derived_he_i_table(text: str) -> list[dict[str, Any]]:
    reader = csv.DictReader(io.StringIO(text))
    rows = []
    for row in reader:
        if not row.get("transition_id"):
            continue
        out = dict(row)
        out["transition_id_int"] = int(float(row["transition_id"]))
        for key in (
            "lower_J",
            "upper_J",
            "wavelength_vac_nm",
            "wavelength_air_nm",
            "wavelength_unc_nm",
            "g_lower",
            "g_upper",
            "A_ki_s-1",
            "f_ik",
            "lande_lower_LS_estimate",
            "lande_upper_LS_estimate",
            "photon_energy_J_derived",
            "lifetime_from_A_derived_s",
        ):
            if key in row and row[key] not in (None, ""):
                out[key + "_num"] = float(row[key])
        rows.append(out)
    return rows


def parse_derived_verified_he_i_rows(text: str) -> list[dict[str, Any]]:
    reader = csv.DictReader(io.StringIO(text))
    rows = []
    for row in reader:
        if row.get("species") == "He I":
            rows.append(dict(row))
    return rows


def parse_collision_table(text: str) -> list[dict[str, Any]]:
    reader = csv.DictReader(io.StringIO(text))
    rows = []
    for row in reader:
        out = dict(row)
        raw_val = (row.get("value") or "").strip()
        out["value"] = None if raw_val == "" else float(raw_val)
        rows.append(out)
    return rows


def read_he_i_levels_from_db(
    access: ExoDataAccess,
    selections: list[tuple[str, str]],
) -> list[dict[str, Any]]:
    """Query selected He I terms from the live SQLite database in read-only mode.

    `selections` contains pairs (configuration with spaces removed, term with
    spaces removed), e.g. ("1s2s", "3S") or ("1s2p", "3P°").
    """
    out = []
    for config_norm, term_norm in selections:
        rows = access.query_db(
            """
            SELECT id, species, configuration, term, j_text, j_value, g_stat,
                   level_cm, level_unc_cm, lande_g, lande_unc, lande_origin,
                   leading_percentages, reference, source_id, retrieved_at
            FROM atomic_levels
            WHERE species = ?
              AND REPLACE(configuration, ' ', '') = ?
              AND REPLACE(term, ' ', '') = ?
            ORDER BY level_cm
            """,
            ("He I", config_norm, term_norm),
        )
        out.extend(rows)
    return out


def db_level_rows_to_metadata(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        rec = dict(row)
        rec["configuration_norm"] = row["configuration"].replace(" ", "")
        rec["term_norm"] = row["term"].replace(" ", "")
        rec["retrieved_at"] = row.get("retrieved_at")
        out.append(rec)
    return out


def nist_html_contains_level_energy(html_text: str, energy_cm: float) -> bool:
    """Check whether the raw NIST level HTML contains an energy string.

    NIST groups thousands with a space (e.g. `159 855.971776`). This is a light
    independent raw-HTML content check, not a replacement for the parsed DB.
    """
    compact = html_text.replace("&nbsp;", " ")
    # Remove spaces between digits to undo NIST's 3-digit grouping.
    import re

    no_spaces = re.sub(r"(?<=\d)\s+(?=\d)", "", compact)
    candidates = {
        f"{energy_cm:.6f}".rstrip("0").rstrip("."),
        f"{energy_cm:.8f}".rstrip("0").rstrip("."),
        str(energy_cm).rstrip("0").rstrip("."),
    }
    return any(cand and cand in no_spaces for cand in candidates)
