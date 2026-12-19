"""Possession consistent with the moment and rest with the ball out. Each test fails on the earlier version."""
import numpy as np
import pandas as pd
import pytest

from football_active_rest.ball import attach_ball_state, ball_states
from football_active_rest.config import MOMENT_VALUES
from football_active_rest.factors import FrameContext, a1_option_value, b2_free_space, b4_depth, o4_support, t1_contain
from football_active_rest.geometry import FrameBuilder
from football_active_rest.loss import loss_features
from football_active_rest.passing import compute_options
from football_active_rest.rest_value import compute_raw, reference_targets, rest_targets, rest_value
from tests.test_rest_value import unit_reference

# home: 1 (natural carrier), 2 (advanced teammate), 3 (deeper teammate); away: 4, 5, 6 (6 is the goalkeeper)
SQUAD = {1: ("home", "CB"), 2: ("home", "CF"), 3: ("home", "CB"), 4: ("away", "CB"), 5: ("away", "CB"), 6: ("away", "GK")}
BASE = {1: (0.0, 0.0), 2: (20.0, 10.0), 3: (-15.0, -5.0), 4: (6.0, 0.0), 5: (25.0, 0.0), 6: (45.0, 0.0)}


# FACTORY: frames of a tiny match. `balls` = ball position per frame; `moments` = moment of the HOME team per frame
#   (the away team gets the mirror); `possession` = the tracking `possession_team` (deliberately independent).
def match_frames(balls, moments="off_org", ball_z=0.2, possession="home", positions=None, frame0=0):
    n = len(balls)
    moments = [moments] * n if isinstance(moments, str) or moments is None else list(moments)
    z = np.broadcast_to(np.asarray(ball_z, float), (n,))
    possession = [possession] * n if isinstance(possession, str) or possession is None else list(possession)
    mirror = {"off_org": "def_org", "def_org": "off_org", "off_trans": "def_trans", "def_trans": "off_trans", "contested": "contested", None: None}
    pos = {**BASE, **(positions or {})}
    rows = []
    for k in range(n):
        for pid, (team, role) in SQUAD.items():
            group = None if role == "GK" else ("centre_back" if role == "CB" else "centre_forward")
            rows.append(dict(match_id=1, frame=frame0 + k, period=1, player_id=pid, team=team, role=role, position_group=group,
                             x=pos[pid][0], y=pos[pid][1], vx=0.0, vy=0.0, conf=1.0, ball_x=balls[k][0], ball_y=balls[k][1], ball_z=z[k],
                             possession_team=possession[k], moment=moments[k] if team == "home" else mirror[moments[k]]))  # fmt: skip
    df = pd.DataFrame(rows)
    df["team"] = pd.Categorical(df["team"], categories=["home", "away"])
    df["possession_team"] = pd.Categorical(df["possession_team"], categories=["home", "away"])
    df["position_group"] = pd.Categorical(df["position_group"], categories=["centre_back", "centre_forward"])
    df["moment"] = pd.Categorical(df["moment"], categories=list(MOMENT_VALUES))
    return df


# TEST: the carrier is the closest to the ball IN THE TEAM OF THE MOMENT, even if an opponent is closer and the
#   tracking `possession_team` says otherwise. Before, the tracking ruled.
def test_carrier_comes_from_the_moment():
    frames = match_frames([(4.5, 0.0)], possession="away")  # 1.5 m from player 4 (away) and 4.5 m from 1 (home)
    b = FrameBuilder(frames, None, 105.0, 68.0)
    home, away = b.state(0, "home"), b.state(0, "away")
    assert home.pid[home.carrier] == 1 and home.possession_own is True
    assert away.pid[away.carrier] == 1 and away.possession_own is False
    flipped = FrameBuilder(match_frames([(4.5, 0.0)], moments="def_org", possession="home"), None, 105.0, 68.0).state(0, "home")
    assert flipped.pid[flipped.carrier] == 4 and flipped.possession_own is False


# TEST: the state limits: <= 4 m and <= 1.5 m height is controlled; farther or higher, after a control,
#   is in flight; without a previous control it is loose. Unknown height does not count against.
def test_ball_state_thresholds():
    def states(balls, **kw):
        return ball_states(match_frames(balls, **kw))

    assert states([(-4.0, 0.0)])["ball_state"].tolist() == ["controlled"]
    assert states([(-4.1, 0.0)])["ball_state"].tolist() == ["loose"]  # there was never a control
    far = states([(0.0, 0.0), (8.0, 15.0)])
    assert far["ball_state"].tolist() == ["controlled", "in_flight"]
    high = states([(0.0, 0.0), (0.5, 0.0), (0.5, 0.0)], ball_z=[0.2, 1.5, 1.6])
    assert high["ball_state"].tolist() == ["controlled", "controlled", "in_flight"]
    assert states([(0.0, 0.0)], ball_z=np.nan)["ball_state"].tolist() == ["controlled"]


# TEST: in flight, the pass origin is the last one to control for 1.5 s (15 frames); at the 16th frame the ball is loose.
#   The carrier (the closest to the ball) may meanwhile be someone else.
def test_flight_keeps_last_passer_for_one_and_a_half_seconds():
    balls = [(0.0, 0.0)] + [(10.0, 15.0)] * 20  # the ball stays near (11 m) player 2, without reaching him
    table = ball_states(match_frames(balls))
    assert table.loc[1:15, "ball_state"].eq("in_flight").all() and (table.loc[1:15, "passer_id"] == 1).all()
    assert table.loc[16:, "ball_state"].eq("loose").all() and table.loc[16:, "passer_id"].isna().all()
    assert (table.loc[1:, "carrier_id"] == 2).all()


# TEST: the memory of the last control is erased when the ball changes team, in a contest, in a blackout and in another period.
def test_flight_memory_resets():
    away_ball = (20.0, 20.0)  # far from everybody
    turnover = match_frames([(0.0, 0.0), away_ball], moments=["off_org", "def_org"])
    assert ball_states(turnover)["ball_state"].tolist() == ["controlled", "loose"]
    duel = match_frames([(0.0, 0.0), away_ball, away_ball], moments=["off_org", "contested", "off_org"])
    out = ball_states(duel)
    assert pd.isna(out.loc[1, "ball_state"]) and pd.isna(out.loc[1, "carrier_id"]) and out.loc[2, "ball_state"] == "loose"
    blackout = pd.concat([match_frames([(0.0, 0.0)]), match_frames([away_ball], frame0=10)], ignore_index=True)
    assert ball_states(blackout)["ball_state"].tolist() == ["controlled", "loose"]
    half = pd.concat([match_frames([(0.0, 0.0)]), match_frames([away_ball], frame0=1).assign(period=2)], ignore_index=True)
    assert ball_states(half)["ball_state"].tolist() == ["controlled", "loose"]
    dead = match_frames([(0.0, 0.0), away_ball], moments=["off_org", None])
    assert pd.isna(ball_states(dead).loc[1, "ball_state"])


# TEST: in flight, the passes start from WHOEVER PASSED; loose, there are no passes (A1 and B4 do not apply), but the containment of the
#   carrier (positional factor) still applies and the loss risk is still defined.
def test_pass_factors_use_the_passer_then_stop():
    balls = [(0.0, 0.0)] + [(10.0, 15.0)] * 20
    b = FrameBuilder(match_frames(balls, positions={3: (-3.0, 8.0)}), None, 105.0, 68.0)
    flying, loose = b.state(5, "home"), b.state(18, "home")
    assert flying.ball_state == "in_flight" and flying.pid[flying.pass_source] == 1 and flying.pid[flying.carrier] == 2
    options = compute_options(flying, FrameContext(flying).xt, FrameContext(flying).model)
    assert options.src == (0.0, 0.0) and flying.carrier in options.idx  # the likely receiver is an option of the passer
    ctx = FrameContext(flying)
    assert a1_option_value(ctx, flying.index_of(3)).w == 1 and b4_depth(ctx, flying.index_of(3)).w == 1
    assert a1_option_value(ctx, flying.index_of(1)).w == 0  # whoever passed is not an option
    ctx = FrameContext(loose)
    me = loose.index_of(3)
    assert loose.ball_state == "loose" and loose.pass_source == -1 and ctx.opts_own is None
    assert a1_option_value(ctx, me).w == 0 and b4_depth(ctx, me).w == 0 and o4_support(ctx, me).w == 0
    assert loss_features(ctx) is not None
    defending = b.state(18, "away")
    assert t1_contain(FrameContext(defending), defending.index_of(4)).w > 0


# TEST: "having the ball" only with it controlled: in flight, the player closest to it can have free space (B2).
def test_nearest_player_is_not_holding_a_flying_ball():
    b = FrameBuilder(match_frames([(0.0, 0.0), (10.0, 15.0)]), None, 105.0, 68.0)
    held, flying = b.state(0, "home"), b.state(1, "home")
    assert b2_free_space(FrameContext(held), held.index_of(1)).w == 0
    assert b2_free_space(FrameContext(flying), flying.carrier).w == 1


# TEST (end to end): in all scored frames, the carrier's team is the one the moment says has the ball, even with
#   the `possession_team` always wrong.
def test_scored_rows_have_the_carrier_of_the_right_team():
    frames = attach_ball_state(match_frames([(4.5, 0.0)] * 40, moments=["off_org"] * 20 + ["def_trans"] * 20, possession="away"))
    targets = reference_targets(frames, 5)
    raw = compute_raw(FrameBuilder(frames, None, 105.0, 68.0), targets)
    carrier_team = raw["carrier_id"].map({pid: team for pid, (team, _) in SQUAD.items()})
    attacking = raw["moment"].isin(["off_org", "off_trans"])
    assert len(raw) > 20 and ((carrier_team == raw["team"]) == attacking).all()


# TEST: whoever has the ball is flagged `on_ball`; with the ball in flight nobody has it.
def test_on_ball_only_when_controlled():
    frames = attach_ball_state(match_frames([(0.5, 0.0), (10.0, 15.0)]))
    assert frames.loc[frames["on_ball"], ["frame", "player_id"]].values.tolist() == [[0, 1]]


# TEST: frames with the ball do not enter the rest targets nor the reference (they are counted separately) and `rest_value`
#   never returns them.
def test_on_ball_frames_are_excluded_from_rest_value():
    frames = attach_ball_state(match_frames([(0.5, 0.0)] * 40))
    rest = pd.DataFrame({"player_id": [1, 3], "period": [1, 1], "start": [0, 0], "end": [39, 39]})
    targets = rest_targets(frames, rest)
    assert set(targets["player_id"]) == {3} and set(targets.attrs["on_ball"]["player_id"]) == {1}
    assert len(targets.attrs["on_ball"]) == 8
    assert 1 not in set(reference_targets(frames, 5)["player_id"])
    scored = rest_value(frames.drop(columns=["ball_state", "carrier_id", "passer_id", "on_ball"]), rest, unit_reference(), length=105.0, width=68.0)
    assert len(scored) == 8 and set(scored["player_id"]) == {3}
    with pytest.raises(ValueError, match="on_ball"):
        rest_targets(frames.drop(columns=["on_ball"]), rest)


# TEST: `contested` frames are neither scored nor enter the reference.
def test_contested_frames_are_not_scored():
    frames = attach_ball_state(match_frames([(0.5, 0.0)] * 40, moments=["contested"] * 20 + ["off_trans"] * 20))
    rest = pd.DataFrame({"player_id": [3], "period": [1], "start": [0], "end": [39]})
    assert rest_targets(frames, rest)["frame"].min() == 20
    assert (reference_targets(frames, 5)["frame"] >= 20).all()
