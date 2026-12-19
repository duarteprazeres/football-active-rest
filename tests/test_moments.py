"""Tests of the game moments with a tiny match in which we KNOW where each transition ends."""
import numpy as np
import pandas as pd
import pytest

from football_active_rest.moments import (
    _first_sustained,
    attach_moments,
    compute_moments,
    possession_changes,
    reorganisation_reference,
    team_shape,
)

HOME, AWAY = 1, 2
COMPACT = [-25.0, -20.0, -18.0, -15.0]  # in the team's own view: 4 players behind the ball (x=0), block of 10 m
STRETCHED = [5.0, 10.0, 20.0, 35.0]  # 0 behind the ball, block of 30 m


# FACTORY: player-frame table of `n` frames. `shape(team, frame)` gives the x (team view) of the 4 outfield players.
# NOTE: the home team attacks +x (x = view), the away team -x (x = -view); the ball is still at x = 0. Each team also has a GK.
def make_df(n, shape):
    rows = []
    for f in range(n):
        for team, tid in (("home", HOME), ("away", AWAY)):
            sign = 1 if team == "home" else -1
            xs = [sign * v for v in shape(team, f)] + [sign * -45.0]
            for k, x in enumerate(xs):
                rows.append((1, f, 1, tid * 100 + k, tid, team, "GK" if k == 4 else "CB", x, float(k), True, 0.0, 0.0, True, None))
    cols = ["match_id", "frame", "period", "player_id", "team_id", "team", "role", "x", "y", "is_detected", "ball_x", "ball_y", "ball_is_detected", "possession_team"]
    df = pd.DataFrame(rows, columns=cols)
    df["team"] = pd.Categorical(df["team"], categories=["away", "home"])
    return df


def make_phases(rows):
    """rows: (start, end, team with ball, phase type with ball, phase type without ball)."""
    return pd.DataFrame(
        [
            {"period": 1, "frame_start": a, "frame_end": b, "team_in_possession_id": t, "team_in_possession_phase_type": p,
             "team_out_of_possession_phase_type": q, "attacking_side": "left_to_right"}
            for a, b, t, p, q in rows
        ]
    )  # fmt: skip


# Scenario: A (0-200) the home team defends in a compact block; B (200-230) the home team wins the ball in a chaotic phase, and the away team
# (which lost it) is stretched until frame 260 and compact from then on; C (230-400) the home team keeps the ball.
def scenario_df(reorg_at=260, start=200):
    def shape(team, f):
        if team == "home":
            return COMPACT
        return STRETCHED if start <= f < reorg_at else COMPACT

    return make_df(400, shape)


SCENARIO_PHASES = make_phases([
    (0, 200, AWAY, "create", "medium_block"),
    (200, 230, HOME, "chaotic", "chaotic"),
    (230, 400, HOME, "create", "medium_block"),
])  # fmt: skip


# TEST: number of players behind the ball and block length, seen from the own team (the away team attacks -x).
def test_team_shape_uses_team_perspective():
    df = scenario_df()
    shape = team_shape(df, np.sort(df["frame"].unique()))
    assert shape.loc[100, "n_behind_home"] == 4 and shape.loc[100, "length_home"] == pytest.approx(10.0)
    assert shape.loc[100, "n_behind_away"] == 4  # away team view: also 4 behind (even though it attacks -x)
    assert shape.loc[210, "n_behind_away"] == 0 and shape.loc[210, "length_away"] == pytest.approx(30.0)


# TEST: the transition ends exactly when the team that lost becomes reorganised (frame 260); the chaotic phase is inside.
def test_transition_ends_at_reorganisation():
    r = compute_moments(scenario_df(), SCENARIO_PHASES)
    f = r.frames.set_index("frame")
    assert f.loc[199, "home_moment"] == "def_org" and f.loc[199, "away_moment"] == "off_org"
    for frame in (200, 229):  # the chaotic contest belongs to nobody
        assert f.loc[frame, "away_moment"] == "contested" and f.loc[frame, "home_moment"] == "contested"
    for frame in (230, 259):  # the transition starts at the effective loss
        assert f.loc[frame, "away_moment"] == "def_trans" and f.loc[frame, "home_moment"] == "off_trans"
    assert f.loc[260, "away_moment"] == "def_org" and f.loc[260, "home_moment"] == "off_org"
    ev = r.transitions.iloc[0]
    assert (ev["winner"], ev["loser"], ev["end_reason"], ev["n_frames"]) == ("home", "away", "reorganised", 30)
    assert (ev["duel_frame"], ev["frame"]) == (200, 230)


# TEST: the reorganisation has to hold for 1 s: a 0.5 s blip does not count.
def test_reorganisation_must_hold_one_second():
    def shape(team, f):
        if team == "home":
            return COMPACT
        flicker = 240 <= f < 245  # compact for only 0.5 s and stretches again
        return COMPACT if (f < 200 or f >= 270 or flicker) else STRETCHED

    r = compute_moments(make_df(400, shape), SCENARIO_PHASES)
    assert r.transitions.iloc[0]["n_frames"] == 40  # from 230 (effective loss) to 270, and not to 240


# TEST: if the team does not reorganise within 12 s, the transition is capped at 120 frames.
# NOTE: the reference is the team's own block, so the scenario has a lot of compact block before (400 frames) and
#       the stretched period (130 frames) is a minority, otherwise "stretched" would become the normal state of that team.
def test_transition_capped_at_12_seconds():
    phases = make_phases([
        (0, 400, HOME, "create", "medium_block"),
        (400, 500, AWAY, "create", "medium_block"),
        (500, 800, HOME, "create", "medium_block"),
    ])  # fmt: skip
    df = make_df(800, lambda team, f: STRETCHED if (team == "away" and 500 <= f < 630) else COMPACT)
    ev = compute_moments(df, phases).transitions.iloc[1]  # the second change of possession (the first is at 400)
    assert (ev["frame"], ev["n_frames"], ev["end_reason"]) == (500, 120, "cap")


# TEST: fixed window (sensitivity): 5 s = 50 frames, ignoring the reorganisation.
def test_fixed_window_for_sensitivity():
    r = compute_moments(scenario_df(), SCENARIO_PHASES, fixed_window_s=5)
    assert r.transitions.iloc[0]["n_frames"] == 50 and r.transitions.iloc[0]["end_reason"] == "fixed"
    f = r.frames.set_index("frame")
    assert f.loc[279, "away_moment"] == "def_trans" and f.loc[280, "away_moment"] == "def_org"  # 5 s from the effective loss


# TEST: a new change of possession before the reorganisation cuts the transition (the team that lost has the ball again).
def test_next_possession_change_ends_transition():
    phases = make_phases([
        (0, 200, HOME, "create", "medium_block"),
        (200, 300, AWAY, "create", "medium_block"),
        (300, 340, HOME, "create", "medium_block"),  # the away team loses the ball and is stretched...
        (340, 400, AWAY, "create", "medium_block"),  # ...but has the ball again 4 s later, without having reorganised
    ])  # fmt: skip
    r = compute_moments(scenario_df(reorg_at=10_000, start=300), phases)
    first, second = r.transitions.iloc[1], r.transitions.iloc[2]  # [0] (frame 200) is the home team losing the ball, already compact
    assert (first["frame"], first["n_frames"], first["end_reason"]) == (300, 40, "chain_end")
    f = r.frames.set_index("frame")
    assert f.loc[339, "away_moment"] == "def_trans" and f.loc[340, "away_moment"] == "off_org"
    # the home team, which loses the ball at 340, is already compact: the second change of possession generates no transition
    assert (second["winner"], second["n_frames"]) == ("away", 0)


# TEST: set pieces, ball out and chaotic phase outside a transition have no moment.
def test_set_plays_and_dead_ball_are_excluded():
    phases = make_phases([
        (0, 100, HOME, "create", "medium_block"),
        (100, 140, HOME, "set_play", "defending_set_play"),  # contiguous and from the same team: set piece
        (150, 200, AWAY, "build_up", "high_block"),  # after a gap of 1 s: restart, not a change in play
        (200, 230, HOME, "set_play", "defending_set_play"),  # the away team loses the ball through a foul: not a recovery
        (230, 260, HOME, "chaotic", "chaotic"),  # chaotic phase without a change of possession: neither transition nor organisation
    ])  # fmt: skip
    r = compute_moments(make_df(300, lambda team, f: COMPACT), phases)
    f = r.frames.set_index("frame")
    assert f.loc[120, "home_moment"] is pd.NA or pd.isna(f.loc[120, "home_moment"])
    assert f.loc[120, "home_sub_phase"] == "set_play" and f.loc[120, "away_sub_phase"] == "defending_set_play"
    assert pd.isna(f.loc[145, "home_moment"]) and pd.isna(f.loc[145, "home_sub_phase"])  # ball out
    assert f.loc[170, "away_moment"] == "off_org" and f.loc[170, "home_moment"] == "def_org"
    assert pd.isna(f.loc[215, "home_moment"]) and pd.isna(f.loc[240, "away_moment"]) and pd.isna(f.loc[240, "home_moment"])
    assert pd.isna(f.loc[280, "away_moment"])
    assert len(r.transitions) == 0  # no change of possession in play in this scenario


# TEST: possession_changes finds only the contiguous changes between teams, without set pieces, and the end of the chain.
def test_possession_changes():
    phases = make_phases([
        (0, 100, HOME, "create", "medium_block"),
        (100, 120, AWAY, "chaotic", "chaotic"),
        (120, 180, AWAY, "finish", "low_block"),
        (180, 200, HOME, "build_up", "high_block"),
        (200, 230, AWAY, "set_play", "defending_set_play"),
    ])  # fmt: skip
    ch = possession_changes(phases, HOME)
    assert ch[["frame", "winner", "loser", "first_end", "chain_end", "after_set_play"]].values.tolist() == [
        [100, "away", "home", 120, 180, False],  # the initial chaotic contest (100-120) is part of the transition
        [180, "home", "away", 180, 200, False],  # no contest: first_end = frame; the following set piece closes the chain
    ]


# TEST (audit): A -> chaotic(B) -> A is a contest that A kept, NOT two changes of possession.
def test_chaotic_duel_kept_by_same_team_is_not_a_change():
    phases = make_phases([
        (0, 100, HOME, "create", "medium_block"),
        (100, 120, AWAY, "chaotic", "chaotic"),  # SkillCorner assigns the contest to the away team...
        (120, 200, HOME, "create", "medium_block"),  # ...but the home team ends up with the ball
    ])  # fmt: skip
    assert possession_changes(phases, HOME).empty
    r = compute_moments(make_df(200, lambda team, f: COMPACT), phases)
    assert len(r.transitions) == 0
    f = r.frames.set_index("frame")
    assert pd.isna(f.loc[110, "home_moment"]) and f.loc[110, "home_sub_phase"] == "chaotic"  # the contest has no moment
    assert f.loc[150, "home_moment"] == "off_org" and f.loc[50, "home_moment"] == "off_org"


# TEST (audit): several consecutive chaotic phases count as ONE contest; A -> chaotic(A) -> B is a loss by A
#        that starts at the start of the contest; a set_play in a previous phase is flagged.
def test_chaotic_runs_collapse_and_loss_starts_at_duel():
    phases = make_phases([
        (0, 100, HOME, "create", "medium_block"),
        (100, 110, HOME, "chaotic", "chaotic"),
        (110, 120, AWAY, "chaotic", "chaotic"),
        (120, 130, HOME, "chaotic", "chaotic"),
        (130, 200, AWAY, "create", "medium_block"),
        (200, 230, AWAY, "set_play", "defending_set_play"),
        (230, 300, HOME, "build_up", "high_block"),
    ])  # fmt: skip
    ch = possession_changes(phases, HOME)
    assert ch[["frame", "winner", "loser", "first_end", "after_set_play"]].values.tolist() == [
        [100, "away", "home", 130, False],  # lost during the contest from 100 to 130
        [230, "home", "away", 230, True],  # right after a set piece by the away team
    ]


# TEST (audit): phases 5 frames apart touch each other; at 6 frames there is ball out and it is not a change in play.
def test_phase_gap_tolerance():
    for gap, expected in ((5, 1), (6, 0)):
        phases = make_phases([(0, 100, HOME, "create", "medium_block"), (100 + gap, 200, AWAY, "create", "medium_block")])
        assert len(possession_changes(phases, HOME)) == expected, gap


# TEST (audit): if the team is only compact DURING the chaotic contest, the transition does not end there: the
#        reorganisation is searched for after the contest (here: stretched from 230 to 260, compact from 260).
def test_reorganisation_is_searched_after_the_chaotic_duel():
    def shape(team, f):
        return STRETCHED if (team == "away" and 230 <= f < 260) else COMPACT

    r = compute_moments(make_df(400, shape), SCENARIO_PHASES)
    ev = r.transitions.iloc[0]
    assert (ev["new_phase_type"], ev["n_frames"], ev["end_reason"]) == ("chaotic", 30, "reorganised")
    f = r.frames.set_index("frame")
    assert f.loc[215, "away_moment"] == "contested"
    assert f.loc[245, "away_moment"] == "def_trans" and f.loc[260, "away_moment"] == "def_org"


# TEST (audit): a transition does not cross a camera blackout and is never labelled "cap" with less than 12 s.
def test_transition_stops_at_camera_blackout():
    phases = make_phases([
        (0, 400, HOME, "create", "medium_block"),
        (400, 500, AWAY, "create", "medium_block"),
        (500, 800, HOME, "create", "medium_block"),
    ])  # fmt: skip
    df = make_df(800, lambda team, f: STRETCHED if (team == "away" and 500 <= f < 630) else COMPACT)
    df = df[~df["frame"].between(550, 589)]  # 4 s blackout in the middle of the transition (the away team lost the ball at 500)
    r = compute_moments(df, phases)
    ev = r.transitions[r.transitions["frame"] == 500].iloc[0]
    assert (ev["n_frames"], ev["end_reason"]) == (50, "blackout")
    f = r.frames.set_index("frame")
    assert f.loc[549, "away_moment"] == "def_trans" and f.loc[590, "away_moment"] == "def_org"
    assert (r.transitions["end_reason"] != "cap").all()


# TEST (audit): a change of possession that starts inside a blackout (no tracking) generates no transition.
def test_change_starting_in_blackout_has_no_transition():
    df = scenario_df(reorg_at=10_000)
    df = df[~df["frame"].between(195, 230)]
    phases = make_phases([(0, 200, AWAY, "create", "medium_block"), (200, 400, HOME, "create", "medium_block")])
    ev = compute_moments(df, phases).transitions.iloc[0]
    assert (ev["n_frames"], ev["end_reason"]) == (0, "blackout")


# TEST (audit): frames in a gap of 1-5 frames between phases have no moment, even inside a transition.
def test_frames_without_phase_inside_a_chain_have_no_moment():
    phases = make_phases([
        (0, 400, HOME, "create", "medium_block"),
        (400, 500, AWAY, "create", "medium_block"),
        (500, 520, HOME, "create", "medium_block"),
        (523, 800, HOME, "create", "medium_block"),  # frames 520, 521 and 522 are missing
    ])  # fmt: skip
    df = make_df(800, lambda team, f: STRETCHED if (team == "away" and 500 <= f < 630) else COMPACT)
    f = compute_moments(df, phases).frames.set_index("frame")
    assert f.loc[519, "away_moment"] == "def_trans" and f.loc[523, "away_moment"] == "def_trans"
    assert pd.isna(f.loc[521, "away_moment"]) and pd.isna(f.loc[521, "home_moment"])


# TEST (audit): a player exactly level with the ball is NOT behind it.
def test_player_level_with_the_ball_is_not_behind():
    def shape(team, f):
        return [0.0, -5.0, -10.0, 5.0]  # one level with the ball (x = 0), two behind, one ahead

    df = make_df(3, shape)
    assert team_shape(df, np.array([0, 1, 2])).loc[1, "n_behind_home"] == 2


# TEST (audit): the thresholds really are the P25 (players behind the ball) and the P75 (block length).
def test_reference_uses_p25_of_players_behind_and_p75_of_length():
    n = 1000
    nb, ln = np.arange(n) % 10, 10.0 + (np.arange(n) % 40)  # 0..9 and 10..49, both uniform
    shape = pd.DataFrame({f"{k}_{t}": v for t in ("home", "away") for k, v in (("n_behind", nb), ("length", ln), ("ball_x", np.zeros(n)))})
    ref = reorganisation_reference(shape, {"home": np.ones(n, bool), "away": np.zeros(n, bool)})
    home = ref[(ref["team"] == "home") & (ref["third"] == 1)].iloc[0]
    assert home["nb_min"] == pytest.approx(np.quantile(nb, 0.25)) and home["nb_min"] < np.median(nb)
    assert home["len_max"] == pytest.approx(np.quantile(ln, 0.75)) and home["len_max"] > np.median(ln)
    assert home["n_frames"] == n and ref[ref["team"] == "away"]["nb_min"].isna().all()  # with no frames in a block there is no reference


# TEST (audit): the reorganisation has to be of CONSECUTIVE frames: a jump in frames (blackout) interrupts it.
def test_first_sustained_requires_consecutive_frames():
    ok = np.ones(30, bool)
    assert _first_sustained(ok, np.arange(30), 10) == 0
    frames = np.r_[np.arange(0, 15), np.arange(100, 115)]  # blackout in the middle
    assert _first_sustained(ok, frames, 10) == 0  # the first 10 frames are before the blackout
    gappy = np.arange(0, 60, 2)  # frames every 2: 10 consecutive elements but not consecutive frames
    assert _first_sustained(np.ones(30, bool), gappy, 10) == -1
    assert _first_sustained(np.ones(5, bool), np.arange(5), 10) == -1


# TEST (audit): a blackout in the middle of a moment splits the interval in two (moments.parquet).
def test_intervals_split_at_camera_blackout():
    df = scenario_df()
    df = df[~df["frame"].between(300, 309)]
    iv = compute_moments(df, SCENARIO_PHASES).intervals
    away_org = iv[(iv["team"] == "away") & (iv["moment"] == "def_org")]
    assert away_org[["start_frame", "end_frame"]].values.tolist() == [[260, 299], [310, 399]]


# TEST: the intervals (moments.parquet) cover exactly the frames with a moment, per team, and add up to 10 frames per second.
def test_intervals_match_frame_labels():
    r = compute_moments(scenario_df(), SCENARIO_PHASES)
    iv = r.intervals
    away = iv[iv["team"] == "away"].set_index("moment")
    assert (away.loc["contested", "start_frame"], away.loc["contested", "end_frame"]) == (200, 229)
    assert (away.loc["def_trans", "start_frame"], away.loc["def_trans", "end_frame"], away.loc["def_trans", "duration_s"]) == (230, 259, 3.0)
    assert away["n_frames"].sum() == r.frames["away_moment"].notna().sum()
    # the home and away intervals are complementary: home off_trans = away def_trans
    home = iv[iv["team"] == "home"].set_index("moment")
    assert home.loc["off_trans", "n_frames"] == away.loc["def_trans", "n_frames"]


# TEST: attach_moments gives each player the moment of HIS team.
def test_attach_moments_by_team():
    df = scenario_df()
    out = attach_moments(df, compute_moments(df, SCENARIO_PHASES))
    row = lambda team: out[(out["frame"] == 240) & (out["team"] == team)].iloc[0]
    assert row("home")["moment"] == "off_trans" and row("away")["moment"] == "def_trans"
    assert len(out) == len(df)


# TEST: in a change of possession with a contest, the 12 s are counted from the effective loss and the contest is `contested`
#   for BOTH teams. Before, the transition started at the start of the contest.
def test_cap_counts_from_the_effective_loss_after_a_duel():
    phases = make_phases([
        (0, 600, HOME, "create", "medium_block"),  # lots of compact block by the away team: it is its reference
        (600, 700, AWAY, "create", "medium_block"),
        (700, 750, HOME, "chaotic", "chaotic"),
        (750, 1000, HOME, "create", "medium_block"),
    ])  # fmt: skip
    df = make_df(1000, lambda team, f: STRETCHED if (team == "away" and 700 <= f < 900) else COMPACT)
    r = compute_moments(df, phases)
    ev = r.transitions[r.transitions["duel_frame"] == 700].iloc[0]
    assert (ev["frame"], ev["n_frames"], ev["end_reason"]) == (750, 120, "cap")
    f = r.frames.set_index("frame")
    assert (f.loc[700:749, ["home_moment", "away_moment"]] == "contested").all().all()
    assert f.loc[750, "away_moment"] == "def_trans" and f.loc[869, "away_moment"] == "def_trans" and f.loc[870, "away_moment"] == "def_org"
    assert possession_changes(phases, HOME)["loss_frame"].tolist() == [600, 750]
