"""Synthetic tests of the per-player summary (attack against defence, short samples, defensive note)."""
import numpy as np
import pandas as pd
import pytest

from football_active_rest.summary import DEFENCE_NOTE, SUMMARY_COLUMNS, player_summary


def rests(player, moment, n, n_reposition, games=3, detected=0.9, inconclusive=0, run=0, excess_value=1.0, label=("well_positioned", "reposition")):
    rows = []
    for k in range(n):
        reposition = k < n_reposition
        rows.append({
            "match_id": 1 + k % games, "player_id": player, "period": 1, "rest_start": 10 * k, "team": "home", "class": label[1] if reposition else label[0],
            "peak_moment": moment, "excess": excess_value + k if reposition else -0.5, "frac_detected": detected, "inconclusive": k < inconclusive,
            "run_dv": 0.3 if k < run else -0.1,
        })  # fmt: skip
    return pd.DataFrame(rows)


def table():
    return pd.concat([rests(7, "off_org", 80, 20, inconclusive=3, run=5), rests(7, "def_trans", 5, 2, games=1), rests(8, "off_trans", 70, 70)], ignore_index=True)


def test_one_row_per_player_and_side_with_all_columns():
    s = player_summary(table())
    assert tuple(s.columns) == SUMMARY_COLUMNS
    assert list(zip(s["player_id"], s["side"])) == [(7, "attack"), (7, "defence"), (8, "attack")]


def test_percentages_counts_and_medians():
    s = player_summary(table()).set_index(["player_id", "side"])
    a = s.loc[(7, "attack")]
    assert (a["n_rests"], a["n_classified"]) == (80, 80)
    assert a["pct_reposition"] == pytest.approx(25.0) and a["pct_well_positioned"] == pytest.approx(75.0)
    assert a["median_excess"] == pytest.approx(np.median(np.arange(20) + 1.0))  # excess of the "reposition" rests only
    assert a["run_opportunities"] == 5 and a["n_inconclusive"] == 3
    assert a["pct_detected"] == pytest.approx(90.0)
    assert s.loc[(8, "attack"), "pct_reposition"] == pytest.approx(100.0)


def test_short_sample_flag_uses_the_study_thresholds():
    s = player_summary(table()).set_index(["player_id", "side"])
    assert not s.loc[(7, "attack"), "short_sample"]  # 80 rests, 3 matches
    assert s.loc[(7, "defence"), "short_sample"]  # 5 rests, 1 match
    assert not s.loc[(8, "attack"), "short_sample"]  # 70 rests, 3 matches
    assert bool(player_summary(table(), min_classified=100).set_index(["player_id", "side"]).loc[(7, "attack"), "short_sample"])


def test_defence_rows_carry_the_note_and_attack_rows_do_not():
    s = player_summary(table())
    assert (s.loc[s["side"] == "defence", "note"] == DEFENCE_NOTE).all()
    assert (s.loc[s["side"] == "attack", "note"] == "").all()
    assert s.attrs["defence_note"] == DEFENCE_NOTE and "spatial" in DEFENCE_NOTE and "indicative" in DEFENCE_NOTE


def test_minutes_and_names():
    by_player = player_summary(table(), minutes=pd.Series({7: 270.0, 8: 90.0}), names={7: "A. Player"})
    assert by_player.loc[by_player["player_id"] == 7, "minutes"].tolist() == [270.0, 270.0]
    assert set(by_player.loc[by_player["player_id"] == 7, "name"]) == {"A. Player"} and by_player.loc[by_player["player_id"] == 8, "name"].iloc[0] == ""
    by_side = player_summary(table(), minutes=pd.Series({(7, "attack"): 120.0, (7, "defence"): 150.0, (8, "attack"): 90.0}))
    assert by_side["minutes"].tolist() == [120.0, 150.0, 90.0]
    assert player_summary(table())["minutes"].isna().all()


def test_unclassified_rests_count_but_do_not_enter_the_percentages():
    t = rests(1, "def_org", 10, 5)
    t.loc[:1, "class"] = np.nan
    s = player_summary(t).iloc[0]
    assert (s["n_rests"], s["n_classified"]) == (10, 8) and s["pct_reposition"] == pytest.approx(100 * 3 / 8)


def test_side_falls_back_to_the_moment_of_onset():
    t = rests(1, "def_org", 4, 2).drop(columns="peak_moment")
    t["moment_onset"] = "off_trans"
    assert player_summary(t)["side"].tolist() == ["attack"]


def test_optional_columns_may_be_missing_and_required_ones_are_checked():
    s = player_summary(rests(1, "off_org", 4, 2).drop(columns=["run_dv", "inconclusive", "match_id", "excess", "frac_detected"]))
    assert s["run_opportunities"].isna().all() and s["n_inconclusive"].isna().all() and np.isnan(s["median_excess"].iloc[0])
    with pytest.raises(ValueError, match="class"):
        player_summary(rests(1, "off_org", 4, 2).drop(columns="class"))
    with pytest.raises(ValueError, match="peak_moment"):
        player_summary(rests(1, "off_org", 4, 2).drop(columns="peak_moment"))
