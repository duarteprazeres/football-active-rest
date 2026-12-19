"""Phase 3: the vectorised evaluation of the candidates must give the SAME as the frozen definition (FrameContext.moved)."""
import json

import numpy as np
import pandas as pd
import pytest

from football_active_rest.action_values import Candidates, evaluate, path_window, prime_context, reach_time
from football_active_rest.config import MOMENTS, Paths
from football_active_rest.factors import FrameContext, factors_for
from football_active_rest.geometry import _U_GRID, FrameBuilder, PitchControl, time_to_reach
from football_active_rest.reference import ReferencePositions
from tests.test_geometry import make_state

POSITIONS = ReferencePositions({}, {}, {"CB": (-25.0, 5.0)})


# FACTORY: random scene with 11 + 11 players (the last of each team is a goalkeeper), velocities, ball and carrier.
def random_scene(seed, possession_own, state=None, group="centre_back"):
    rng = np.random.default_rng(seed)
    def side(n, low, high):
        return [(rng.uniform(low, high), rng.uniform(-30, 30), rng.uniform(-3, 3), rng.uniform(-3, 3)) for _ in range(n)]
    own, opp = side(10, -35, 35) + [(-48.0, 0.0)], side(10, -35, 35) + [(48.0, 0.0)]
    carrier = int(rng.integers(0, 10)) if possession_own else 11 + int(rng.integers(0, 10))
    everyone = own + opp
    ball = (everyone[carrier][0] + rng.uniform(-1, 1), everyone[carrier][1] + rng.uniform(-1, 1))
    s = make_state(own, opp, ball=ball, carrier=carrier, gk_own=(10,), gk_opp=(10,))
    s.possession_own = possession_own
    s.group = np.array([group] * s.n, dtype=object)
    s.v_max = rng.uniform(7.0, 9.0, s.n)
    s.a0 = rng.uniform(4.5, 6.5, s.n)
    if state == "in_flight":
        passer = (carrier + 1) % 10 if possession_own else 11 + (carrier - 11 + 1) % 10
        s.ball_state, s.passer = "in_flight", int(passer)
    elif state == "loose":
        s.ball_state, s.passer = "loose", -1
    return s


# FACTORY: random candidates near the player, including his own position, positions far away and next to the carrier.
def random_candidates(s, i, seed, n=9):
    rng = np.random.default_rng(seed + 1000)
    x = np.r_[s.x[i], s.x[i] + rng.uniform(-12, 12, n - 3), s.x[s.carrier] + 2.0, s.x[s.carrier] - 6.0]
    y = np.r_[s.y[i], s.y[i] + rng.uniform(-12, 12, n - 3), s.y[s.carrier] + 1.0, s.y[s.carrier] + 4.0]
    return np.clip(x, -52, 52), np.clip(y, -33, 33), np.r_[s.vx[i], rng.uniform(-6, 6, n - 1)], np.r_[s.vy[i], rng.uniform(-6, 6, n - 1)]


def assert_matches_scalar(ctx, i, x, y, vx, vy, moment):
    fast = evaluate(Candidates(ctx, i, x, y, vx, vy), moment)
    for n in range(len(x)):
        moved = ctx.moved(i, x[n], y[n], vx[n], vy[n])
        for f in factors_for(moment):
            slow = f.compute(moved, i)
            raw, w = fast[f.name][0][n], fast[f.name][1][n]
            assert w == pytest.approx(slow.w, abs=1e-9), (f.name, n, "w", w, slow.w)
            if slow.w > 0:
                assert raw == pytest.approx(slow.raw, rel=1e-7, abs=1e-9), (f.name, n, raw, slow.raw)


# TEST (the contract): in random scenes, with the team attacking and defending, ball controlled, in flight and loose, and players
#   of the last line or not, each vectorised factor equals the one computed candidate by candidate by the frozen definition.
@pytest.mark.parametrize("moment", MOMENTS)
@pytest.mark.parametrize("state", [None, "in_flight", "loose"])
def test_vectorised_factors_match_the_frozen_definition(moment, state):
    attacking = moment.startswith("off")
    for seed in range(4):
        s = random_scene(seed, attacking, state, group=("centre_back", "winger")[seed % 2])
        ctx = FrameContext(s, reference=POSITIONS, p_loss=0.2)
        rng = np.random.default_rng(seed)
        own = [j for j in s.outfield(True) if j != (s.carrier if s.ball_state in (None, "controlled") else -9)]
        players = [int(p) for p in rng.choice(own, 3, replace=False)]
        deepest = int(s.outfield(True)[np.argmin(s.x[s.outfield(True)])])
        if deepest in own:
            players.append(deepest)  # one of the last line
        if state == "in_flight" and attacking:
            players += [int(s.passer), int(s.carrier)]  # whoever passed and the one closest to the ball
        for i in players:
            assert_matches_scalar(ctx, i, *random_candidates(s, i, seed), moment)


# TEST: without reference positions, the cover factors do not apply (as in the definition).
def test_vectorised_factors_without_reference_positions():
    s = random_scene(7, False)
    assert_matches_scalar(FrameContext(s), 2, *random_candidates(s, 2, 7), "def_org")


# TEST: the pass window is the maximum of `v x gate` at the path positions, like A1 computed position by position; it does not
#   exist when defending nor for whoever passed.
def test_path_window_is_the_best_option_along_the_way():
    s = random_scene(3, True)
    i = int(next(j for j in s.outfield(True) if j != s.carrier))
    ctx = FrameContext(s, p_loss=0.1)
    path = np.random.default_rng(0).uniform(-25, 25, (5, 4, 2))
    value, w = path_window(ctx, i, path)
    from football_active_rest.factors import a1_option_value

    slow = [max(a1_option_value(ctx.moved(i, px, py), i).raw for px, py in path[n]) for n in range(5)]
    assert w.tolist() == [1.0] * 5 and value == pytest.approx(slow, rel=1e-7)
    assert path_window(ctx, int(s.carrier), path)[1].tolist() == [0.0] * 5
    d = random_scene(3, False)
    assert path_window(FrameContext(d), 1, path)[1].tolist() == [0.0] * 5


PATHS = Paths()
HAVE_DATA = (PATHS.processed / "frames.parquet").exists() and (PATHS.processed / "factor_reference.parquet").exists()


# TEST (real data): the contract also holds in real frames, with the trained models and the players' profiles.
@pytest.mark.data
@pytest.mark.skipif(not HAVE_DATA, reason="needs data/processed")
def test_vectorised_factors_match_on_real_frames():
    import pyarrow.parquet as pq

    from football_active_rest.passing import PassModel, XThreat

    pf = pq.ParquetFile(PATHS.processed / "frames.parquet")
    frames = pf.read_row_group(0).to_pandas()
    mid = int(frames["match_id"].iloc[0])
    meta = json.load(open(PATHS.raw_match(mid) / f"{mid}_match.json"))
    builder = FrameBuilder(frames, pd.read_parquet(PATHS.processed / "player_profile.parquet"), float(meta["pitch_length"]), float(meta["pitch_width"]))
    xt, model = XThreat.load(PATHS.processed / "xt_surface.npy"), PassModel.load(PATHS.processed / "pass_model.json")
    positions = ReferencePositions.from_frame(pd.read_parquet(PATHS.processed / "reference_positions.parquet"))
    rng = np.random.default_rng(5)
    for moment in MOMENTS:
        pool = frames.loc[(frames["moment"] == moment) & frames["position_group"].notna() & ~frames["on_ball"] & (frames["conf"] >= 0.5), ["frame", "player_id", "team"]]
        for r in pool.iloc[rng.choice(len(pool), 12, replace=False)].itertuples(index=False):
            s = builder.state(int(r.frame), str(r.team))
            i = s.index_of(int(r.player_id))
            ctx = FrameContext(s, xt, model, positions, p_loss=0.1)
            assert_matches_scalar(ctx, i, *random_candidates(s, i, int(r.frame) % 97, n=7), moment)


# TEST: the random scenes really exercise all the factors (otherwise the equivalence above could pass vacuously).
def test_random_scenes_exercise_every_factor():
    seen = {}
    for moment in MOMENTS:
        for state in (None, "in_flight"):
            for seed in range(4):
                s = random_scene(seed, moment.startswith("off"), state, group=("centre_back", "winger")[seed % 2])
                ctx = FrameContext(s, reference=POSITIONS, p_loss=0.2)
                for i in [int(j) for j in s.outfield(True) if j != s.carrier]:
                    x, y, vx, vy = random_candidates(s, i, seed)
                    for name, (raw, w) in evaluate(Candidates(ctx, i, x, y, vx, vy), moment).items():
                        spread = float(np.ptp(raw[w > 0])) if (w > 0).sum() > 1 else 0.0
                        seen[name] = max(seen.get(name, 0.0), spread)
    every = {f.name for m in MOMENTS for f in factors_for(m)}
    assert set(seen) == every
    assert not [name for name, spread in seen.items() if spread <= 0]  # each one applied and varied between candidates


# TEST: the fast version of `time_to_reach` gives the same result up to rounding: at random, at the table nodes, beyond
#   it, at zero distance and at zero velocity (on both sides).
def test_reach_time_matches_time_to_reach():
    rng = np.random.default_rng(0)
    n = 400_000
    d = np.r_[rng.uniform(0, 5, n), rng.uniform(0, 120, n), rng.uniform(0, 3000, n // 10), 0.0, 1e-12, 1e-7]
    m = len(d)
    v = rng.uniform(-9, 9, m)
    v[::7] = 0.0
    a0, vm, dm = rng.uniform(3.5, 7.5, m), rng.uniform(5.9, 9.5, m), rng.uniform(3.0, 6.0, m)
    np.testing.assert_allclose(reach_time(d, v, a0, vm, dm), time_to_reach(d, v, a0, vm, dm), rtol=0, atol=1e-12)
    a0, vm = 5.0, 8.0
    nodes = np.r_[_U_GRID[:5000], _U_GRID[-5000:]] * vm**2 / a0  # distances that fall exactly on the nodes
    np.testing.assert_allclose(reach_time(nodes, 0.0, a0, vm, 4.3), time_to_reach(nodes, 0.0, a0, vm, 4.3), rtol=0, atol=1e-12)
    broad = reach_time(d[:50][:, None], v[:50], 5.0, 8.0, 4.3)
    assert broad.shape == (50, 50)
    np.testing.assert_allclose(broad, time_to_reach(d[:50][:, None], v[:50], 5.0, 8.0, 4.3), rtol=0, atol=1e-12)


# TEST: the pitch control filled in by the fast route is that of `PitchControl`.
def test_primed_pitch_control_matches():
    s = random_scene(11, True)
    fast, slow = prime_context(FrameContext(s)).pc, PitchControl(s)
    np.testing.assert_allclose(fast.influence, slow.influence, rtol=0, atol=1e-12)
    np.testing.assert_allclose(fast.control(drop=[3, 14]), slow.control(drop=[3, 14]), atol=1e-12)
    assert fast.grid_shape == slow.grid_shape and np.array_equal(fast.cx, slow.cx) and fast.area == slow.area
