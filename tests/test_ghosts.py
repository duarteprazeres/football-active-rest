"""Synthetic tests of the single-match ghosts: contract with the clips, packaged thresholds, warning, edge cases."""
import copy
import warnings

import numpy as np
import pandas as pd
import pytest

from football_active_rest import ghosts as G
from football_active_rest.clips import STEPS
from football_active_rest.defaults import load_defaults
from football_active_rest.ghosts import prepare_match, rest_ghosts
from football_active_rest.space_d34 import replan_group
from test_phase3 import synthetic_match

REST = {"player_id": 3, "period": 1, "start": 0, "end": 130, "team": "home", "duration": 13.1, "frac_detected": 1.0, "mean_conf": 1.0}


@pytest.fixture(scope="module")
def frames():
    return synthetic_match(seed=5, frames=131)


@pytest.fixture(scope="module")
def model(frames):
    return prepare_match(frames)


@pytest.fixture(scope="module")
def result(frames, model):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return rest_ghosts(frames, REST, model=model)


def test_result_follows_the_contract_of_the_clips(result):
    rest, ghosts = result["rest"], result["ghosts"]
    assert rest["class"] in ("well_positioned", "reposition") and rest["category"] in ("well_positioned", "reposition")
    assert rest["match_id"] == 999 and rest["rest_start"] == 0 and rest["period"] == 1 and rest["clip_frame"] == rest["peak_frame"]
    assert ghosts and set(ghosts) <= {"pause", "run", "chaser"}
    for positions in ghosts.values():
        assert positions.shape == (STEPS + 1, 2) and np.isfinite(positions).all()
    assert not result["instants"].empty and result["instants"]["is_rest"].all()


def test_the_verdict_uses_the_packaged_thresholds(result):
    rest, defaults = result["rest"], load_defaults()
    expected = defaults["reposition_thresholds"]["by_moment"][rest["peak_moment"]]["delta"][int(rest["peak_tercile"])]
    assert rest["delta_rep"] == pytest.approx(expected)
    assert (rest["excess"] > 0) == (rest["class"] == "reposition")
    assert rest["excess"] == pytest.approx(rest["co_walk_rep"] - rest["delta_rep"])


def test_the_ghost_is_the_replanning_of_the_d34_engine(result, model):
    at = result["rest"]["clip_frame"]
    ctx = model.context
    planned = replan_group(ctx.builders["causal"], at, "home", [(3, "walk")], True, ctx.damping[("causal", model.config.predict_s)], ctx.grid, model.config, {}, ctx.first_frame[1])
    if "pause" in result["ghosts"]:
        assert np.allclose(result["ghosts"]["pause"], planned[0]["pos"])


def test_warns_only_while_the_threshold_marker_exists(frames):
    pending = copy.deepcopy(load_defaults())
    pending["reposition_thresholds"]["PENDING_RECALIBRATION"] = "recompute"
    with pytest.warns(UserWarning, match="PENDING_RECALIBRATION"):
        rest_ghosts(frames, REST, model=prepare_match(frames, defaults=pending))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = rest_ghosts(frames, REST, model=prepare_match(frames, defaults=load_defaults()))
    assert out["rest"]["class"] is not None


def test_the_model_can_be_reused_and_gives_the_same_answer(frames, model, result):
    again = rest_ghosts(frames, pd.DataFrame([REST]), model=model)
    assert again["rest"]["excess"] == result["rest"]["excess"]
    assert {k: v.tolist() for k, v in again["ghosts"].items()} == {k: v.tolist() for k, v in result["ghosts"].items()}


def test_focus_run_draws_at_the_best_moment_to_set_off(frames, model):
    out = rest_ghosts(frames, REST, model=model, focus="run")
    assert out["rest"]["category"] == "run_opportunity" and out["rest"]["clip_frame"] == int(out["rest"]["run_frame"])
    assert "run" in out["ghosts"]  # in this scene running beats resting (run_dv > 0)


def test_a_rest_without_usable_instants_has_no_verdict_and_no_ghosts(frames, model):
    out = rest_ghosts(frames, {**REST, "start": 120, "end": 130}, model=model)
    assert out["rest"]["class"] is None and out["ghosts"] == {} and out["instants"].empty


def test_the_result_draws_a_clip(result, frames, tmp_path):
    pytest.importorskip("matplotlib")
    pytest.importorskip("PIL")
    from football_active_rest.clips import plot_rest_clip

    path = tmp_path / "clip.png"
    plot_rest_clip(result["rest"], frames, path=path, ghosts=result["ghosts"])
    assert path.stat().st_size > 1000


def test_bad_inputs_fail_with_a_clear_message(frames, model):
    with pytest.raises(ValueError, match="focus"):
        rest_ghosts(frames, REST, model=model, focus="both")
    with pytest.raises(ValueError, match="lacks the column"):
        prepare_match(frames.drop(columns=["on_ball"]))
    with pytest.raises(ValueError, match="single match"):
        prepare_match(pd.concat([frames, frames.assign(match_id=1000)]))
    with pytest.raises(ValueError, match="end"):
        rest_ghosts(frames, {"player_id": 3, "period": 1, "start": 0}, model=model)
    wrong = copy.deepcopy(load_defaults())
    wrong["model"]["defence_variant"] = "compact"
    with pytest.raises(ValueError, match="engine"):
        prepare_match(frames, defaults=wrong)


def test_the_module_exports_only_what_is_documented():
    assert set(G.__all__) == {"MatchModel", "prepare_match", "rest_ghosts"}
