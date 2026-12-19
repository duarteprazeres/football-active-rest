"""Gates G1-G4 of d34: the application of the pre-registered rules to synthetic data."""
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_d34_gates as gates  # noqa: E402
from football_active_rest.simulate import SPRINT  # noqa: E402
from football_active_rest.space_value import N_ACTIONS  # noqa: E402


def instants(n: int, moment: str, **columns) -> pd.DataFrame:
    base = {
        "match_id": 1, "frame": np.arange(n), "period": 1, "player_id": 7, "team": "home", "moment": moment, "is_rest": True,
        "walk_signal_m": 0.0, "run_signal_m": 0.0, "walk_corridor": 5.0, "fact_corridor": 5.0, "walk_foe_end": 5.0, "walk_mate_end": 8.0,
    }  # fmt: skip
    return pd.DataFrame({**base, **{k: (np.asarray(v) if hasattr(v, "__len__") else v) for k, v in columns.items()}})


def flagged(n: int, k: int, value: float = 1.0) -> np.ndarray:
    """n values, the first k with `value` and the rest with 0."""
    out = np.zeros(n)
    out[:k] = value
    return out


def test_combine_lets_a_failure_dominate_and_a_missing_cell_make_the_gate_unassessable():
    assert gates.combine(True, True) is True
    assert gates.combine(True, False, None) is False
    assert gates.combine(True, None) is None
    assert gates.verdict(None) == "NOT ASSESSABLE" and gates.verdict(True) == "PASSES" and gates.verdict(False) == "FAILS"


@pytest.mark.parametrize(("walk_new", "run_new", "ok"), [(10, 40, True), (11, 40, False), (8, 40, True), (10, 43, True), (10, 44, False)])
def test_g1_pause_must_not_exceed_d27_and_run_may_exceed_it_by_three_points(walk_new, run_new, ok):
    old = instants(100, "off_org", walk_signal_m=flagged(100, 10), run_signal_m=flagged(100, 40))
    new = instants(100, "off_org", walk_signal_m=flagged(100, walk_new), run_signal_m=flagged(100, run_new))
    table, passed = gates.gate_g1(old, new)
    assert passed is ok and len(table) == 2


def test_g1_only_counts_attacking_rest_instants_finite_in_both():
    old = instants(100, "off_org", walk_signal_m=flagged(100, 10), run_signal_m=0.0)
    new = instants(100, "off_org", walk_signal_m=flagged(100, 10), run_signal_m=0.0)
    new.loc[:49, "walk_signal_m"] = np.nan  # only the 50 rows finite in both enter
    table, passed = gates.gate_g1(old, new)
    assert table["n"].tolist() == [50, 100] and passed is True
    assert gates.gate_g1(old, new.assign(moment="def_org"))[1] is None  # no attacking pairs: not assessable


@pytest.mark.parametrize(("more", "ok"), [(15, True), (16, False), (-10, True)])
def test_g2_behind_the_real_line_may_rise_at_most_one_and_a_half_points(more, ok):
    old = instants(1000, "def_org", walk_signal_m=flagged(1000, 100, 1.0))  # 10.0 %; each row is worth 0.1 pp
    new = instants(1000, "def_org", walk_signal_m=flagged(1000, 100 + more, 1.0))
    assert gates.gate_g2(old, new)[1] is ok


def g3_pair(away_old, away_new, empty_old, empty_new, over_old, over_new, n=100):
    def make(away, empty, over):
        return instants(n, "def_org", walk_corridor=5.0 + flagged(n, away, 1.0), walk_foe_end=5.0 + flagged(n, empty, 10.0), walk_mate_end=8.0 - flagged(n, over, 7.0))

    return make(away_old, empty_old, over_old), make(away_new, empty_new, over_new)


@pytest.mark.parametrize(
    ("args", "ok"),
    [
        ((60, 40, 20, 10, 2, 3), True),  # drops 20 pp; empty space drops; overlap +1 pp
        ((60, 46, 20, 10, 2, 3), False),  # drops only 14 pp
        ((60, 40, 20, 20, 2, 3), False),  # the empty space does not drop
        ((60, 40, 20, 10, 2, 5), False),  # overlap +3 pp
        ((60, 45, 20, 10, 2, 4), True),  # drops exactly 15 pp; overlap +2 pp
    ],
)
def test_g3_needs_the_corridor_to_drop_15_points_the_empty_space_to_drop_and_overlap_to_rise_at_most_2(args, ok):
    table, passed = gates.gate_g3(*g3_pair(*args))
    assert passed is ok and len(table) == 4 and table["verdict"].tolist()[-1] == "informative"


def test_the_sprint_top2_counts_the_observed_sprints_with_fewer_than_two_better_sprints():
    kinds_sprint = np.flatnonzero(gates.KINDS == SPRINT)
    v = np.zeros((3, N_ACTIONS + 1))
    v[:, kinds_sprint] = -1.0
    v[0, kinds_sprint[0]] = 5.0  # best sprint, observed: top-2
    v[1, kinds_sprint[1]] = 5.0  # observed is the 2nd best
    v[1, kinds_sprint[2]] = 6.0
    v[2, kinds_sprint[3]] = -9.0  # observed is the worst: outside the top-2
    observed = np.array([kinds_sprint[0], kinds_sprint[1], kinds_sprint[3]])
    top, some = gates.sprint_top2(v, observed)
    assert some.tolist() == [0, 1, 2] and top.tolist() == [0, 1]
    # an observed action that is not a sprint does not count
    top, some = gates.sprint_top2(v, np.array([0, 0, 0]))
    assert len(some) == 0 and len(top) == 0


# --- G4 ----------------------------------------------------------------------------------------------------------------------------


def h5b_data(n: int, informative: bool, seed: int = 0):
    rng = np.random.default_rng(seed)
    observed = rng.integers(0, N_ACTIONS, n)
    out = {}
    for s in gates.SOURCES:
        v = rng.normal(size=(n, N_ACTIONS + 1))
        if informative:
            v[np.arange(n), observed] += 3.0  # V knows the observed action: the gain over E + I is clearly positive
        out[s] = {"v": v, "e": rng.normal(size=(n, N_ACTIONS + 1)), "i": rng.normal(size=(n, N_ACTIONS + 1)), "x": rng.normal(size=(n, N_ACTIONS + 1)), "observed": observed}
    return out


def h5b_meta(n: int) -> pd.DataFrame:
    return pd.DataFrame({"match_id": np.repeat([10, 11, 12], n // 3), "period": 1, "frame": np.tile(np.arange(n // 3) * 7, 3), "moment": np.tile(list(gates.MOMENTS), n // 4 + 1)[:n]})


G4 = partial(gates.gate_g4, ci=partial(gates.rep.block_ci, n_boot=100), block_frames=50)


def test_g4_passes_when_the_new_model_is_identical_and_when_both_gains_are_not_positive():
    n = 1200
    meta, data = h5b_meta(n), {h: h5b_data(n, True, seed=1) for h in gates.H5B_HORIZONS}
    rows, sprint, ok = G4(meta, data, data, "20")
    assert ok is True and (rows["verdict"] == "PASSES").all() and len(rows) == 4 * 2 * 2 and len(sprint) == 2
    uninformative = {h: h5b_data(n, False, seed=2) for h in gates.H5B_HORIZONS}
    assert G4(meta, uninformative, uninformative, "20")[2] is True


def test_g4_fails_when_the_new_model_loses_a_gain_that_the_old_one_had():
    n = 1200
    meta = h5b_meta(n)
    old = {h: h5b_data(n, True, seed=3) for h in gates.H5B_HORIZONS}
    new = {h: h5b_data(n, False, seed=3) for h in gates.H5B_HORIZONS}  # same observed, V with no information
    rows, _, ok = G4(meta, old, new, "20")
    assert ok is False
    assert (rows["verdict"] == "FAILS").any() and not rows.loc[rows["verdict"] == "FAILS", "keeps the positive"].all()


def test_g4_sprint_top2_must_not_fall_more_than_three_points():
    n = 1200
    meta = h5b_meta(n)
    old = {h: h5b_data(n, True, seed=4) for h in gates.H5B_HORIZONS}
    new = {h: {s: dict(d) for s, d in old[h].items()} for h in gates.H5B_HORIZONS}
    sprint_cols = np.flatnonzero(gates.KINDS == SPRINT)
    for h in gates.H5B_HORIZONS:  # worsens only the V of the sprint actions (the gain over E + I stays positive)
        v = new[h]["causal"]["v"].copy()
        v[:, sprint_cols] -= np.random.default_rng(5).normal(3.0, 3.0, (n, len(sprint_cols)))
        new[h]["causal"]["v"] = v
    _, sprint, ok = G4(meta, old, new, "20")
    assert (sprint["verdict"] == "FAILS").all() and ok is False


def test_g4_is_unassessable_when_a_cell_has_too_few_rows():
    meta, data = h5b_meta(120), {h: h5b_data(120, True, seed=6) for h in gates.H5B_HORIZONS}  # 30 rows per moment (< 100)
    rows, _, ok = G4(meta, data, data, "20")
    assert ok is None and (rows["verdict"] == "NOT ASSESSABLE").all()


# --- report notes --------------------------------------------------------------------------------------------------------


def test_the_g2_run_note_reads_the_numbers_from_the_table_and_says_whether_it_is_within_the_slack():
    table = pd.DataFrame([
        {"mode": "pause", "n": 10, "d27 (%)": 5.0, "d34 (%)": 5.1, "difference (pp)": 0.1, "limit (pp)": 1.5, "verdict": "PASSES"},
        {"mode": "run", "n": 10, "d27 (%)": 4.95, "d34 (%)": 6.25, "difference (pp)": 1.30, "limit (pp)": 1.5, "verdict": "informative"},
    ])  # fmt: skip
    note = gates.g2_run_note(table)
    assert "+1.30 pp" in note and "4.95 %" in note and "6.25 %" in note and "within the slack of 1.50 pp" in note
    table.loc[1, "difference (pp)"] = 1.8
    assert "outside the slack" in gates.g2_run_note(table)
    assert gates.g2_run_note(table.iloc[:1]) == ""


def test_the_declared_notes_are_in_the_generator():
    assert "identical by construction" in gates.G1_NOTE and "depends on the horizon" in gates.SPRINT_NOTE
    assert "0.517 m" in " ".join(gates.LIMITS) and "g_rel" in " ".join(gates.LIMITS)
