"""Tests of the loaders for phases, events and aggregates."""
import pandas as pd
import pytest

from football_active_rest.config import Paths
from football_active_rest.io import load_aggregates, load_dynamic_events, load_phases

from conftest import MATCH_ID


# TEST: the phases load and carry the columns the package uses.
def test_load_phases(synthetic_paths):
    ph = load_phases(MATCH_ID, synthetic_paths)
    assert len(ph) == 16 and {"frame_start", "frame_end", "team_in_possession_phase_type"} <= set(ph.columns)


# TEST: a phases file without the expected columns fails right away, with a clear message.
def test_load_phases_missing_column(synthetic_paths):
    f = synthetic_paths.raw_match(MATCH_ID) / f"{MATCH_ID}_phases_of_play.csv"
    pd.read_csv(f).drop(columns=["frame_end"]).to_csv(f, index=False)
    with pytest.raises(ValueError, match="frame_end"):
        load_phases(MATCH_ID, synthetic_paths)


# TEST: dynamic events and aggregates are read from the right places; an invalid `kind` raises an error.
def test_load_events_and_aggregates(tmp_path):
    paths = Paths(root=tmp_path)
    raw = paths.raw_match(7)
    raw.mkdir(parents=True)
    pd.DataFrame({"event_id": [1, 2], "event_type": ["passing_option", "off_ball_run"]}).to_csv(raw / "7_dynamic_events.csv", index=False)
    (paths.raw / "aggregates").mkdir(parents=True)
    pd.DataFrame({"player_id": [5], "psv99": [31.2]}).to_csv(paths.raw / "aggregates" / "aus1league_physicalaggregates_20242025.csv", index=False)
    assert load_dynamic_events(7, paths)["event_type"].tolist() == ["passing_option", "off_ball_run"]
    assert load_aggregates("physical", paths).loc[0, "player_id"] == 5
    with pytest.raises(ValueError, match="kind"):
        load_aggregates("nope", paths)


# TEST (real data): the aggregates have `player_id` and join with the players of the interim table.
@pytest.mark.data
def test_real_aggregates_join_on_player_id():
    from football_active_rest.io import load_interim

    paths = Paths()
    if not (paths.raw / "aggregates").exists() or not paths.interim_file(1886347).exists():
        pytest.skip("no real data")
    agg = load_aggregates("physical", paths)
    players = set(load_interim(1886347, paths)["player_id"])
    assert len(players & set(agg["player_id"])) >= 15  # most players of the match are in the aggregates
