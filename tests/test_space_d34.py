"""The final model for the 20 matches (compact_half_d33 + dynamic_d33) in the `space_d27` configuration. All synthetic."""
import numpy as np
import pytest

from football_active_rest import space_d34
from football_active_rest.passing import XThreat
from football_active_rest.space_d27 import CONFIG, MatchContext
from football_active_rest.space_d27 import choice_features as choice_features_d27
from football_active_rest.space_d27 import score_group as score_group_d27
from football_active_rest.space_d32 import RealWorldD32
from football_active_rest.space_d34 import (
    ATTACK_OFFSIDE,
    DEF_VARIANT,
    choice_features,
    output_folder,
    replan_group,
    score_group,
)
from football_active_rest.space_mpc import replan_many
from football_active_rest.space_value import DEFENCE_DEFAULT, N_ACTIONS
from test_phase3 import synthetic_match

DAMPING = {("causal", 1.3): (1.0, 0.5), ("stored", 1.3): (1.0, 0.5), ("causal", 1.0): (1.0, 0.5), ("stored", 1.0): (1.0, 0.5), ("causal", 3.0): (1.0, 0.5), ("stored", 3.0): (1.0, 0.5)}


def context(frames):
    return MatchContext.build(frames, None, 105.0, 68.0, 5, 1, DAMPING, XThreat())


@pytest.fixture(scope="module")
def frames():
    return synthetic_match(seed=5, frames=91)


@pytest.fixture(scope="module")
def ctx(frames):
    return context(frames)


def players(frames, n=3):
    return [int(p) for p in frames.loc[(frames["team"].astype(str) == "home") & (frames["role"] != "GK"), "player_id"].unique()[:n]]


def same_row(a: dict, b: dict) -> None:
    assert set(a) == set(b)
    for key in a:
        assert np.array_equal(np.asarray(a[key], float), np.asarray(b[key], float), equal_nan=True) or np.allclose(a[key], b[key], atol=1e-9, equal_nan=True), key


def test_the_two_models_of_the_d34_are_the_ones_of_the_decision_and_always_explicit(ctx, frames, monkeypatch):
    assert (DEF_VARIANT, ATTACK_OFFSIDE) == ("compact_half_d33", "dynamic_d33")
    seen = []

    def spy(*args, **kwargs):
        seen.append((kwargs.get("def_variant"), kwargs.get("attack_offside")))
        return []

    monkeypatch.setattr(space_d34, "replan_many_d32", spy)
    replan_group(ctx.builders["causal"], 10, "home", [(players(frames, 1)[0], "walk")], False, (1.0, 0.5), ctx.grid)
    assert seen == [("compact_half_d33", "dynamic_d33")]  # never the defaults of `space_d32`


@pytest.mark.parametrize("attacking", [False, True])
def test_with_d22_and_static_the_d34_replanning_reproduces_the_d27_one(ctx, frames, attacking):
    requests = [(p, mode) for p in players(frames) for mode in ("walk", "run")]
    ref = replan_many(ctx.builders["causal"], 10, "home", requests, attacking, (1.0, 0.5), ctx.grid, None, CONFIG, DEFENCE_DEFAULT)
    got = replan_group(ctx.builders["causal"], 10, "home", requests, attacking, (1.0, 0.5), ctx.grid, def_variant="d22", attack_offside="static")
    for a, b in zip(ref, got):
        assert np.allclose(a["pos"], b["pos"], atol=1e-12) and np.allclose(a["vel"], b["vel"], atol=1e-12)
        assert a["actions"] == b["actions"] and a["kinds"] == b["kinds"] and a["fallback"] == b["fallback"] and a["unobserved"] == b["unobserved"] and a["last_read"] == b["last_read"]


@pytest.mark.parametrize("attacking", [False, True])
def test_with_d22_and_static_the_d34_scores_reproduce_the_d27_ones(ctx, frames, attacking):
    rows = [(p, 1) for p in players(frames)]
    ref = score_group_d27(ctx, 10, "home", attacking, rows)
    got = score_group(ctx, RealWorldD32(ctx.builders["stored"], ctx.grid), 10, "home", attacking, rows, def_variant="d22", attack_offside="static")
    assert len(ref) == len(got) == 3
    for a, b in zip(ref, got):
        same_row(a, b)


@pytest.mark.parametrize("attacking", [False, True])
def test_the_final_scores_have_the_d27_columns_and_finite_values(ctx, frames, attacking):
    rows = [(p, 1) for p in players(frames)]
    rw = RealWorldD32(ctx.builders["stored"], ctx.grid)
    got = score_group(ctx, rw, 10, "home", attacking, rows)
    ref = score_group_d27(ctx, 10, "home", attacking, rows)
    assert set(got[0]) == set(ref[0])
    for row in got:
        assert np.isfinite([row["fact_v"], row["walk_v"], row["run_v"], row["walk_corridor"], row["run_foe_end"]]).all()
    alone = score_group(ctx, rw, 10, "home", attacking, rows[:1], modes=("walk",))[0]
    assert "run_v" not in alone and alone["walk_v"] == pytest.approx(got[0]["walk_v"]) and alone["fact_v"] == pytest.approx(got[0]["fact_v"])


def test_the_factual_path_is_scored_with_the_pause_gate_so_co_stays_on_the_d27_footing_when_attacking(ctx, frames):
    rows = [(p, 1) for p in players(frames)]
    rw = RealWorldD32(ctx.builders["stored"], ctx.grid)
    dynamic = score_group(ctx, rw, 10, "home", True, rows, attack_offside="dynamic_d33")
    static = score_group(ctx, rw, 10, "home", True, rows, attack_offside="static")
    for a, b in zip(dynamic, static):
        assert a["fact_v"] == pytest.approx(b["fact_v"])  # the real path uses the rest gate (the static one of `space_d27`)
        assert np.isfinite(a["walk_v"]) and np.isfinite(a["run_v"])


@pytest.mark.parametrize("attacking", [False, True])
def test_the_shared_world_cache_does_not_mix_variants(ctx, frames, attacking):
    requests = [(p, mode) for p in players(frames, 2) for mode in ("walk", "run")]
    kwargs = dict(builder=ctx.builders["causal"], frame=10, team="home", requests=requests, attacking=attacking, damping=(1.0, 0.5), grid=ctx.grid)
    shared: dict = {}
    first = replan_group(**kwargs, worlds=shared, def_variant="d22", attack_offside="static")
    final = replan_group(**kwargs, worlds=shared)  # the same cache, another variant
    fresh_first = replan_group(**kwargs, def_variant="d22", attack_offside="static")
    fresh_final = replan_group(**kwargs)
    for a, b in zip(first, fresh_first):
        assert np.array_equal(a["pos"], b["pos"]) and a["actions"] == b["actions"]
    for a, b in zip(final, fresh_final):
        assert np.array_equal(a["pos"], b["pos"]) and a["actions"] == b["actions"]


@pytest.mark.parametrize("attacking", [False, True])
def test_the_final_replanning_never_reads_frames_after_the_delayed_instant(frames, attacking):
    rng = np.random.default_rng(23)
    perturbed = frames.copy()
    late = perturbed["frame"] > 34  # the last step reads 10 + 9 * 3 - 3 = 34
    perturbed.loc[late, ["x", "y"]] += rng.normal(0.0, 8.0, (int(late.sum()), 2))
    perturbed.loc[late, "ball_x"] += 12.0
    requests = [(p, mode) for p in players(frames, 2) for mode in ("walk", "run")]
    runs = [replan_group(context(f).builders["causal"], 10, "home", requests, attacking, (1.0, 0.5), context(f).grid) for f in (frames, perturbed)]
    for a, b in zip(*runs):
        assert np.array_equal(a["pos"], b["pos"]) and a["actions"] == b["actions"]


@pytest.mark.parametrize("source", ["causal", "stored"])
@pytest.mark.parametrize("attacking", [False, True])
def test_with_d22_and_static_the_d34_choice_features_reproduce_the_d27_ones(ctx, frames, source, attacking):
    pid = players(frames, 1)[0]
    ref = choice_features_d27(ctx, 10, "home", pid, 1, attacking, 3.0, source, {})
    got = choice_features(ctx, 10, "home", pid, 1, attacking, 3.0, source, {}, def_variant="d22", attack_offside="static")
    for key in ("v", "e", "i", "x"):
        assert np.allclose(ref[key], got[key], atol=1e-9), key
    assert ref["observed"] == got["observed"]


@pytest.mark.parametrize("attacking", [False, True])
@pytest.mark.parametrize("h", [1.0, 3.0])
def test_the_final_choice_features_have_the_shapes_of_the_d27_ones_and_the_d27_placebo(ctx, frames, attacking, h):
    pid = players(frames, 1)[0]
    ref = choice_features_d27(ctx, 10, "home", pid, 1, attacking, h, "causal", {})
    worlds: dict = {}
    got = choice_features(ctx, 10, "home", pid, 1, attacking, h, "causal", worlds)
    assert got["v"].shape == got["x"].shape == got["i"].shape == got["e"].shape == (N_ACTIONS + 1,) and 0 <= got["observed"] < N_ACTIONS
    assert np.isfinite(got["v"]).all()
    assert np.allclose(got["x"], ref["x"]) and np.allclose(got["e"], ref["e"]) and np.allclose(got["i"], ref["i"]) and got["observed"] == ref["observed"]
    assert len(worlds) == 1 and choice_features(ctx, 10, "home", pid, 1, attacking, h, "causal", worlds)["v"] == pytest.approx(got["v"])


def test_the_output_folder_never_touches_the_frozen_artefacts(tmp_path):
    processed = tmp_path / "processed"
    assert output_folder(processed, None, False) == processed / "d34"
    assert output_folder(processed, None, True) == processed / "d34" / "smoke"
    for frozen in ("d27", "d32", "d33"):
        for smoke in (False, True):
            with pytest.raises(ValueError, match="frozen"):
                output_folder(processed, processed / frozen, smoke)
            with pytest.raises(ValueError, match="frozen"):
                output_folder(processed, processed / frozen / "smoke", smoke)
    with pytest.raises(ValueError, match="official"):
        output_folder(processed, processed / "d34", True)  # smoke mode does not write in the official folder
    with pytest.raises(ValueError, match="smoke"):
        output_folder(processed, processed / "d34" / "smoke", False)  # the official run does not use the smoke folder
    assert output_folder(processed, tmp_path / "other", False) == tmp_path / "other"
