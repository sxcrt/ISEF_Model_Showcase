"""Read-only parsers for HAZEL 2.0 helium atomic model reference files.

The original HAZEL files are never modified. `hazel/data/helium.atom` is parsed
as a 5-term / 4-line helium model; `src/hazel/io_py.f90` is parsed to verify the
hardcoded values used by the Python path (`read_model_file`), which does not
read `helium.atom`.
"""

from __future__ import annotations

import re
from typing import Any

# HAZEL term order in both helium.atom and io_py.f90::read_model_file.
HAZEL_TERM_ROLES = {
    1: {"label": "2^3S", "configuration": "1s2s", "S": 1.0, "parity": "even"},
    2: {"label": "2^3P", "configuration": "1s2p", "S": 1.0, "parity": "odd"},
    3: {"label": "3^3S", "configuration": "1s3s", "S": 1.0, "parity": "even"},
    4: {"label": "3^3P", "configuration": "1s3p", "S": 1.0, "parity": "odd"},
    5: {"label": "3^3D", "configuration": "1s3d", "S": 1.0, "parity": "even"},
}
HAZEL_LINE_ROLES = {
    1: {
        "label": "10830",
        "transition": "2^3S -> 2^3P",
        "wavelength_nm_air_nominal": 1082.90911,
    },
    2: {
        "label": "3888",
        "transition": "2^3S -> 3^3P",
        "wavelength_nm_air_nominal": 388.86046,
    },
    3: {
        "label": "7065",
        "transition": "2^3P -> 3^3S",
        "wavelength_nm_air_nominal": 706.57085,
    },
    4: {
        "label": "5876",
        "transition": "2^3P -> 3^3D",
        "wavelength_nm_air_nominal": 587.59663,
    },
}


def _j_values_for_term(L: int, S: float) -> list[float]:
    if abs(S - round(S)) < 1e-9:
        return [float(j) for j in range(int(abs(L - S)), int(L + S) + 1)]
    # half-integer S: enumerate in steps of one
    out = []
    j = abs(L - S)
    while j <= L + S + 1e-9:
        out.append(float(j))
        j += 1.0
    return out


def parse_hazel_atom_file(text: str) -> dict[str, Any]:
    """Parse the HAZEL `helium.atom` text format into a structured model."""
    lines = [
        ln.strip()
        for ln in text.splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    idx = 0
    is2 = int(lines[idx].split()[0])
    idx += 1
    n_terms = int(lines[idx].split()[0])
    idx += 1
    # is2 = 2*S for the model; helium triplet has 2*S = 2
    S = is2 / 2.0
    terms = []
    for _ in range(n_terms):
        header = lines[idx].split()
        idx += 1
        term_index = int(header[0])
        two_L = int(header[1])
        L = two_L // 2
        J_values = _j_values_for_term(L, S)
        energies = []
        for _j in J_values:
            energies.append(float(lines[idx].split()[0]))
            idx += 1
        role = HAZEL_TERM_ROLES.get(term_index, {})
        terms.append(
            {
                "hazel_term_index": term_index,
                "L": L,
                "S": S,
                "two_L": two_L,
                "J_values": J_values,
                "relative_energies_cm": energies,
                "label": role.get("label"),
                "configuration": role.get("configuration"),
                "parity": role.get("parity"),
            }
        )
    n_lines = int(lines[idx].split()[0])
    idx += 1
    transitions = []
    for _ in range(n_lines):
        parts = lines[idx].split()
        idx += 1
        line_index = int(parts[0])
        lower_term_index = int(parts[1])
        upper_term_index = int(parts[2])
        A_ul = float(parts[3].replace("d", "e").replace("D", "e"))
        wavelength_A = float(parts[4])
        raw_params = [float(p.replace("d", "e").replace("D", "e")) for p in parts[5:]]
        role = HAZEL_LINE_ROLES.get(line_index, {})
        transitions.append(
            {
                "hazel_line_index": line_index,
                "lower_hazel_term_index": lower_term_index,
                "upper_hazel_term_index": upper_term_index,
                "lower_term_label": HAZEL_TERM_ROLES.get(lower_term_index, {}).get(
                    "label"
                ),
                "upper_term_label": HAZEL_TERM_ROLES.get(upper_term_index, {}).get(
                    "label"
                ),
                "A_ul_s": A_ul,
                "wavelength_A": wavelength_A,
                "wavelength_nm": wavelength_A / 10.0,
                "wavelength_frame": "air (HAZEL convention; validated against NIST air 10830 component)",
                "raw_parameters": raw_params,
                "line_label": role.get("label"),
                "transition_role": role.get("transition"),
            }
        )
    if idx != len(lines):
        remaining = lines[idx:]
        if any(remaining):
            raise ValueError(f"Unparsed trailing HAZEL atom content: {remaining[:3]!r}")
    return {
        "format": "HAZEL helium.atom (5-term / 4-line helium model)",
        "is2": is2,
        "S": S,
        "n_terms": n_terms,
        "n_lines": n_lines,
        "terms": terms,
        "transitions": transitions,
    }


def parse_hazel_io_py_source(text: str) -> dict[str, Any]:
    """Extract the hardcoded 5-term/4-line model from io_py.f90::read_model_file."""
    file_model: dict[int, str] = {}
    for match in re.finditer(r"fileModel\((\d+)\)\s*=\s*'([^']*)'", text):
        file_model[int(match.group(1))] = match.group(2)

    lsto: list[int] = []
    for match in re.finditer(r"lsto2\((\d+)\)\s*=\s*(\d+)", text):
        idx = int(match.group(1))
        val = int(match.group(2))
        while len(lsto) < idx:
            lsto.append(0)
        lsto[idx - 1] = val

    energy_map: dict[tuple[int, int], float] = {}
    for match in re.finditer(
        r"energy\((\d+)\s*,\s*(\d+)\)\s*=\s*([-+]?[0-9]*\.?[0-9]+(?:[dDeE][-+]?\d+)?)",
        text,
    ):
        energy_map[(int(match.group(1)), int(match.group(2)))] = float(
            match.group(3).replace("d", "e").replace("D", "e")
        )

    # Reconstruct terms using lsto2 and energy entries
    is2 = int(file_model.get(1, "2").strip())
    S = is2 / 2.0
    n_terms = int(file_model.get(2, str(len(lsto))).strip())
    terms = []
    for term_idx in range(1, n_terms + 1):
        two_L = lsto[term_idx - 1]
        L = two_L // 2
        J_values = _j_values_for_term(L, S)
        energies = []
        for J in J_values:
            two_J = int(round(2 * J))
            key = (term_idx, two_J)
            energies.append(energy_map.get(key))
        role = HAZEL_TERM_ROLES.get(term_idx, {})
        terms.append(
            {
                "hazel_term_index": term_idx,
                "L": L,
                "S": S,
                "two_L": two_L,
                "J_values": J_values,
                "relative_energies_cm": energies,
                "label": role.get("label"),
                "configuration": role.get("configuration"),
                "parity": role.get("parity"),
            }
        )

    # Transition lines in fileModel are the entries with 8 numeric fields
    transitions = []
    for idx in sorted(file_model):
        s = file_model[idx].strip()
        parts = s.split()
        if len(parts) == 8:
            try:
                line_index = int(parts[0])
                lower = int(parts[1])
                upper = int(parts[2])
                A = float(parts[3].replace("d", "e").replace("D", "e"))
                wl_A = float(parts[4])
                raw_params = [float(p) for p in parts[5:]]
            except ValueError:
                continue
            role = HAZEL_LINE_ROLES.get(line_index, {})
            transitions.append(
                {
                    "hazel_line_index": line_index,
                    "lower_hazel_term_index": lower,
                    "upper_hazel_term_index": upper,
                    "lower_term_label": HAZEL_TERM_ROLES.get(lower, {}).get("label"),
                    "upper_term_label": HAZEL_TERM_ROLES.get(upper, {}).get("label"),
                    "A_ul_s": A,
                    "wavelength_A": wl_A,
                    "wavelength_nm": wl_A / 10.0,
                    "wavelength_frame": "air (HAZEL convention)",
                    "raw_parameters": raw_params,
                    "line_label": role.get("label"),
                    "transition_role": role.get("transition"),
                }
            )
    return {
        "format": "HAZEL 2.0 io_py.f90::read_model_file hardcoded model",
        "is2": is2,
        "S": S,
        "n_terms": n_terms,
        "n_lines": len(transitions),
        "terms": terms,
        "transitions": transitions,
        "read_model_file_hardcoded": True,
        "reads_helium_atom": False,
        "notes": "Python path generates fileModel in memory and never reads hazel/data/helium.atom",
    }


def verify_hazel_atom_vs_hardcoded(atom_model: dict, hardcoded_model: dict) -> dict:
    """Compare parsed helium.atom with the hardcoded Python-path model."""
    diffs = []
    if atom_model["n_terms"] != hardcoded_model["n_terms"]:
        diffs.append(f"n_terms {atom_model['n_terms']} != {hardcoded_model['n_terms']}")
    for ta, th in zip(atom_model["terms"], hardcoded_model["terms"]):
        if ta["L"] != th["L"]:
            diffs.append(f"term {ta['hazel_term_index']}: L differs")
        if ta["J_values"] != th["J_values"]:
            diffs.append(f"term {ta['hazel_term_index']}: J list differs")
        for ja, ea, eh in zip(
            ta["J_values"], ta["relative_energies_cm"], th["relative_energies_cm"]
        ):
            if ea is None or eh is None or abs(ea - eh) > 1e-12:
                diffs.append(
                    f"term {ta['hazel_term_index']} J={ja}: energy {ea} != {eh}"
                )
    for la, lh in zip(atom_model["transitions"], hardcoded_model["transitions"]):
        for key in ("A_ul_s", "wavelength_A"):
            if la[key] != lh[key]:
                diffs.append(
                    f"line {la['hazel_line_index']}: {key} {la[key]} != {lh[key]}"
                )
    return {"identical": not diffs, "differences": diffs}
