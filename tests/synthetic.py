"""Clearly identified synthetic fixtures for validation tests only.

These are NOT physical He I data and are never used as a substitute for
registered ExoData/NIST values.
"""

from __future__ import annotations

from atomic_physics_engine.provenance import Provenance  # noqa: F401
from atomic_physics_engine.quantities import ParameterRecord, QualityStatus
from atomic_physics_engine.registry import (
    AtomicDataRegistry,
    AtomicLevel,
    build_magnetic_components,
)


def _q(
    name,
    value,
    unit,
    source_key="SYNTHETIC_FIXTURE",
    status=QualityStatus.VERIFIED,
    **kw,
):
    return ParameterRecord(
        name=f"{kw.get('target', 'SYN')}.{name}",
        value=value,
        unit=unit,
        status=status,
        source_key=source_key,
        provenance={
            "source_key": source_key,
            "notes": "SYNTHETIC TEST FIXTURE (not physical data)",
        },
        target=kw.get("target", "SYN"),
        **{k: v for k, v in kw.items() if k != "target"},
    )


def make_level(
    level_id="SYN_LEVEL_1",
    *,
    config="synthetic",
    term="SYNTHETIC",
    L=1.0,
    S=1.0,
    J=1.0,
    parity="odd",
    energy_cm=1000.0,
    lande_g=1.5,
    g_stat=None,
    source_key="SYNTHETIC_FIXTURE",
):
    if g_stat is None:
        g_stat = 2 * J + 1
    target = level_id
    quantities = {
        "J": _q("J", J, "dimensionless", source_key, target=target),
        "L": _q("L", L, "dimensionless", source_key, target=target),
        "S": _q("S", S, "dimensionless", source_key, target=target),
        "g_stat": _q("g_stat", g_stat, "dimensionless", source_key, target=target),
        "energy_cm": _q("energy_cm", energy_cm, "cm^-1", source_key, target=target),
        "energy_unc_cm": _q("energy_unc_cm", 0.001, "cm^-1", source_key, target=target),
        "lande_g": _q("lande_g", lande_g, "dimensionless", source_key, target=target),
        "lande_g_uncertainty": _q(
            "lande_g_uncertainty",
            None,
            "dimensionless",
            source_key,
            status=QualityStatus.MISSING,
            target=target,
            missing_exactly="synthetic missing uncertainty",
        ),
    }
    sublevels = []
    for i in range(int(round(2 * J + 1))):
        M = -J + i
        gM = lande_g * M
        sublevels.append({"M": M, "gM": gM, "g_J_M": gM})
    return AtomicLevel(
        level_id=level_id,
        species="X I",
        element="X",
        ionization_stage=0,
        isotope="synthetic",
        configuration=config,
        configuration_raw=config,
        term=term,
        term_raw=term,
        parity=parity,
        quantities=quantities,
        magnetic_sublevels=sublevels,
        source_keys=[source_key],
        model_scope="synthetic",
        quality_note="SYNTHETIC TEST FIXTURE - not physical data",
    )


def make_registry_with_synthetic_levels():
    reg = AtomicDataRegistry()
    reg.add_source(
        "SYNTHETIC_FIXTURE",
        {
            "source_key": "SYNTHETIC_FIXTURE",
            "source_type": "synthetic_test_fixture",
            "reference": "SYNTHETIC TEST FIXTURE - not physical atomic data",
            "notes": "Used only for validation logic tests",
        },
    )
    reg.add_species(
        {
            "species": "X I",
            "element": "X",
            "Z": 1,
            "ionization_stage": 0,
            "isotope": "synthetic",
        }
    )
    return reg
