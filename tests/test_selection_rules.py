"""E1 selection rule and magnetic sublevel tests."""

from __future__ import annotations

from atomic_physics_engine.registry import (
    build_magnetic_components,
    evaluate_e1_selection_rules,
)
from synthetic import make_level


def test_he_i_10830_all_three_components_are_e1_allowed(built_model):
    lower = [lv for lv in built_model.levels.values() if lv.term == "2^3S"][0]
    assert lower.J == 1.0
    assert lower.term == "2^3S" and lower.parity == "even"
    for tr in built_model.transitions.values():
        upper = built_model.get_level(tr.upper_level_id)
        sel = evaluate_e1_selection_rules(lower, upper)
        assert sel["allowed"] is True
        assert sel["parity_change"] is True
        assert sel["delta_S_zero"] is True
        assert sel["delta_L"] == 1.0
        assert sel["delta_J"] in (-1.0, 0.0, 1.0)
        assert tr.selection_rules["allowed"] is True


def test_synthetic_forbidden_transitions():
    # All levels are clearly synthetic fixtures, not physical data.
    lower = make_level("SYN_L", L=1.0, S=1.0, J=2.0, parity="odd")
    same_parity = make_level("SYN_SAME_PARITY", L=2.0, S=1.0, J=2.0, parity="odd")
    assert not evaluate_e1_selection_rules(lower, same_parity)["allowed"]
    delta_s = make_level("SYN_SINGLET", L=2.0, S=0.0, J=2.0, parity="even")
    assert not evaluate_e1_selection_rules(lower, delta_s)["delta_S_zero"]
    delta_j = make_level("SYN_DJ3", L=2.0, S=1.0, J=4.0, parity="even")
    assert not evaluate_e1_selection_rules(lower, delta_j)["allowed"]
    j0a = make_level("SYN_J0A", L=0.0, S=0.0, J=0.0, parity="even")
    j0b = make_level("SYN_J0B", L=1.0, S=0.0, J=0.0, parity="odd")
    assert not evaluate_e1_selection_rules(j0a, j0b)["delta_J_allowed"]
    delta_l2 = make_level("SYN_DL2", L=3.0, S=1.0, J=3.0, parity="even")
    assert not evaluate_e1_selection_rules(lower, delta_l2)["delta_L_allowed"]
    allowed = make_level("SYN_OK", L=2.0, S=1.0, J=3.0, parity="even")
    assert evaluate_e1_selection_rules(lower, allowed)["allowed"]


def test_magnetic_sublevels_and_components(built_model):
    levels = {lv.J: lv for lv in built_model.levels.values() if lv.term == "2^3P"}
    lower = [lv for lv in built_model.levels.values() if lv.term == "2^3S"][0]
    assert [s["M"] for s in lower.magnetic_sublevels] == [-1.0, 0.0, 1.0]
    assert [s["g_J_M"] for s in lower.magnetic_sublevels] == [-2.0, 0.0, 2.0]
    upper0 = levels[0.0]
    assert len(upper0.magnetic_sublevels) == 1
    assert upper0.magnetic_sublevels[0]["g_J_M"] == 0.0
    upper2 = levels[2.0]
    assert len(upper2.magnetic_sublevels) == 5
    assert upper2.magnetic_sublevels[0]["M"] == -2.0
    assert upper2.magnetic_sublevels[-1]["M"] == 2.0
    # counts of allowed magnetic components: J1->J0 3, J1->J1 7, J1->J2 9
    expected = {"HeI_10830_J1_J0": 3, "HeI_10830_J1_J1": 7, "HeI_10830_J1_J2": 9}
    for tid, comp in built_model.transitions.items():
        assert len(comp.magnetic_components) == expected[tid]
        assert len(comp.magnetic_components) == len(
            build_magnetic_components(lower, built_model.get_level(comp.upper_level_id))
        )
        for c in comp.magnetic_components:
            assert c["q"] in (-1, 0, 1)
            assert abs(c["q"] - (c["M_upper"] - c["M_lower"])) < 1e-12
            assert (
                abs(c["g_u_M_u_minus_g_l_M_l"] - (c["gM_upper"] - c["gM_lower"]))
                < 1e-12
            )
