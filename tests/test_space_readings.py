"""Phase 3b: the two readings of a rest."""
import numpy as np
import pandas as pd
import pytest

from football_active_rest.opportunity import IS_REST_ACTION
from football_active_rest.space_readings import (
    classify_reposition,
    gain_per_energy,
    line_flags,
    readings,
    reposition_thresholds,
    resting_was_as_good,
    run_opportunity,
    with_thresholds,
)


# FACTORY: instants with V = 0 in all actions, except what the test changes.
def instants(rows):
    out = []
    for r in rows:
        v, e = np.zeros(25), np.r_[np.full(9, 5.0), np.full(16, 105.0)]
        v[r.get("walk_action", 1)] = r.get("walk", 0.0)
        v[r.get("run_action", 17)] = r.get("run", 0.0)
        base = {
            "match_id": r.get("match", 1), "frame": r["frame"], "period": 1, "player_id": 7, "team": "home", "moment": r.get("moment", "off_org"),
            "position_group": "centre_back", "is_rest": r.get("rest", True), "rest_start": 0 if r.get("rest", True) else -1, "inside_rest": True,
            "in_choice": not r.get("rest", True), "grid": True, "context_conf": 1.0, "observed": r.get("observed", 0), "ball_xt": r.get("xt", 0.1),
            "factual_eligible": True, "vf": r.get("vf", 0.0), "ef": 5.0,
        }  # fmt: skip
        out.append({**base, **{f"v{k}": v[k] for k in range(25)}, **{f"e{k}": e[k] for k in range(25)}})
    return pd.DataFrame(out)


def test_the_two_readings_use_only_their_own_actions():
    t = readings(instants([{"frame": 0, "walk": 2.0, "run": 7.0, "vf": 0.5}]))
    r = t.iloc[0]
    assert r["co_walk"] == pytest.approx(1.5) and r["dv_run"] == pytest.approx(5.0) and r["de_run"] == pytest.approx(100.0)
    assert IS_REST_ACTION[int(r["best_walk"])] and not IS_REST_ACTION[int(r["best_run"])]
    assert gain_per_energy(r["dv_run"], r["de_run"]) == pytest.approx(5.0)
    assert np.isnan(gain_per_energy([-1.0, 3.0], [100.0, 2.0])).all()


def test_threshold_leaves_the_match_out_and_follows_the_ball_tercile():
    rows = []
    for match in (1, 2, 3):
        for k in range(300):
            xt = (k % 3) * 0.1 + 0.05
            rows.append({"frame": k * 10, "match": match, "rest": False, "xt": xt, "walk": (match == 1) * 100.0 + 10.0 * xt})
    table = readings(instants(rows))
    th = reposition_thresholds(table)
    own = th[(th["match_id"] == 1)].set_index("tercile")["delta"]
    assert own.is_monotonic_increasing and own.max() < 10.0  # match 1 (with huge values) does not enter its own threshold
    assert th[th["match_id"] == 2]["delta"].max() > 100.0
    out = with_thresholds(table, th)
    first = out[(out["match_id"] == 1) & (out["ball_xt"] > 0.2)].iloc[0]
    assert first["tercile"] == 2 and first["delta"] == pytest.approx(own[2])
    assert reposition_thresholds(table, stratify=False)["tercile"].eq(0).all()


def test_a_rest_needs_a_sustained_excess_to_be_told_to_reposition():
    def one(values):
        t = readings(instants([{"frame": 10 * k, "walk": v} for k, v in enumerate(values)]))
        t["delta"], t["tercile"] = 1.0, 0
        return classify_reposition(t).iloc[0]

    assert one([0.0, 3.0, 3.0, 0.0])["class"] == "reposition"
    assert one([0.0, 1.9, 0.0, 0.0])["class"] == "well_positioned"  # a single instant above the threshold is not enough
    assert pd.isna(one([5.0])["class"])
    r = one([0.0, 3.0, 3.0, 0.0])
    assert r["co_walk_rep"] == pytest.approx(3.0) and r["excess"] == pytest.approx(2.0)


def test_run_opportunity_reports_the_best_window_without_classifying():
    t = readings(instants([{"frame": 0, "run": 1.0}, {"frame": 10, "run": 4.0, "run_action": 20}, {"frame": 20, "run": 6.0, "run_action": 20}]))
    r = run_opportunity(t).iloc[0]
    assert r["run_dv"] == pytest.approx(5.0) and r["run_de"] == pytest.approx(100.0) and r["run_action"] == 20 and "class" not in r


def test_runs_where_resting_was_as_good():
    good = readings(instants([{"frame": 10 * k, "rest": False, "observed": 17, "walk": 1.0} for k in range(3)]))
    bad = readings(instants([{"frame": 10 * k, "rest": False, "observed": 17, "vf": 9.0} for k in range(3)]))
    assert resting_was_as_good(good)["as_good"].tolist() == [True] and resting_was_as_good(bad)["as_good"].tolist() == [False]


# TEST: the real-line signal goes to the peak instant of each reading and stays empty when attacking.
def test_line_flags_point_at_the_peak_of_each_reading():
    table = pd.DataFrame({
        "match_id": 1, "player_id": 7, "period": 1, "frame": [0, 10, 20], "moment": ["def_org", "def_org", "off_org"],
        "walk_drop_real": [2.0, 0.0, 0.0], "run_drop_real": [0.0, 3.0, 0.0], "fact_drop": [1.0, 0.0, 0.0], "fact_drop_real": [0.0, 0.0, 0.0],
    })  # fmt: skip
    rests = pd.DataFrame({"match_id": 1, "player_id": 7, "period": 1, "peak_frame": [0.0, 20.0, np.nan], "run_frame": [10.0, 20.0, 10.0]})
    out = line_flags(rests, table)
    assert out["walk_behind_real"].tolist()[:2] == [True, pd.NA] and out["peak_false_break"].iloc[0] and pd.isna(out["walk_behind_real"].iloc[2])
    assert out["run_behind_real"].tolist() == [True, pd.NA, True] and out["run_drop_real"].iloc[0] == 3.0
