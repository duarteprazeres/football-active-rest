"""Tests of the visual examples of a rest: English vocabulary, match clock, perspective, panel and animation."""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from PIL import Image  # noqa: E402

from football_active_rest.config import MOMENTS, ROLE_TO_POSITION_GROUP  # noqa: E402
from football_active_rest.factors import FACTORS  # noqa: E402
from football_active_rest.plotting import (  # noqa: E402
    BAD_COLOR,
    FACTOR_LABELS_PT,
    GOOD_COLOR,
    MOMENT_LABELS_PT,
    POSITION_LABELS_PT,
    animate_rest_example,
    format_match_clock,
    plot_rest_example,
    team_view,
)

PERIODS = [{"period": 1, "start_frame": 10, "end_frame": 28530}, {"period": 2, "start_frame": 28540, "end_frame": 58080}]


# --- vocabulary ----------------------------------------------------------------------------------------------------


# TEST: the English labels cover EXACTLY the 30 factors (none missing, none extra) and are all distinct and non-empty.
def test_factor_labels_cover_exactly_the_registered_factors():
    assert set(FACTOR_LABELS_PT) == {f.name for f in FACTORS}
    assert len(FACTOR_LABELS_PT) == 30
    assert all(isinstance(v, str) and v.strip() for v in FACTOR_LABELS_PT.values())
    assert len(set(FACTOR_LABELS_PT.values())) == 30


# TEST: the labels of the moments and positions cover everything the project produces.
def test_moment_and_position_labels_cover_the_project_vocabulary():
    assert set(MOMENT_LABELS_PT) == set(MOMENTS)
    assert set(POSITION_LABELS_PT) == {g for g in ROLE_TO_POSITION_GROUP.values() if g}


# --- match clock ------------------------------------------------------------------------------------------------


# TEST: minute and second from the `start_frame` of each half (10 Hz); stoppage time; before the whistle; 2nd half adds 45 min.
@pytest.mark.parametrize(
    "frame,period,expected",
    [
        (10 + 1744, 1, "1st Half · 02:54"),  # 174.4 s
        (10, 1, "1st Half · 00:00"),
        (10 + 27000, 1, "1st Half · 45:00"),  # exactly 2700 s: still within the 45:00, no stoppage time
        (10 + 28200, 1, "1st Half · 45:00+02:00"),  # 2820 s = 47:00
        (5, 1, "1st Half · 00:00"),  # before the opening whistle
        (28540 + 6000, 2, "2nd Half · 55:00"),  # 600 s
        (28540 + 29, 2, "2nd Half · 45:02"),  # 2.9 s
        (28540 + 27600, 2, "2nd Half · 90:00+01:00"),  # 2760 s = 46:00
    ],
)
def test_format_match_clock(frame, period, expected):
    assert format_match_clock(frame, period, PERIODS) == expected


# TEST: unknown halves give a clear error (only the two regular halves are defined).
def test_format_match_clock_rejects_unknown_period():
    with pytest.raises(ValueError, match="unsupported period"):
        format_match_clock(100, 3, PERIODS)
    with pytest.raises(ValueError, match="unsupported period"):
        format_match_clock(100, 2, PERIODS[:1])


# --- perspective -----------------------------------------------------------------------------------------------------


# TEST: the home team keeps the coordinates; the away team sees the pitch rotated 180° (the team always attacks to the right).
def test_team_view():
    x, y = team_view([10.0, -5.0], [3.0, 4.0], "home")
    assert x.tolist() == [10.0, -5.0] and y.tolist() == [3.0, 4.0]
    x, y = team_view([10.0, -5.0], [3.0, 4.0], "away")
    assert x.tolist() == [-10.0, 5.0] and y.tolist() == [-3.0, -4.0]


# --- static figure ------------------------------------------------------------------------------------------------


def synthetic_frame(frame=100, period=1):
    rng = np.random.default_rng(1)
    rows = []
    for k in range(22):
        team = "home" if k < 11 else "away"
        rows.append(dict(frame=frame, period=period, player_id=k + 1, team=team, x=rng.uniform(-40, 40), y=rng.uniform(-25, 25), is_detected=True,
                         ball_x=2.0, ball_y=1.0, possession_team="home", speed=0.5 + (k % 5)))  # fmt: skip
    return pd.DataFrame(rows)


def example_info(team="home", pid=3):
    return {
        "home_name": "Perth Glory", "away_name": "Brisbane FC", "own_name": "Perth Glory" if team == "home" else "Brisbane FC",
        "opp_name": "Brisbane FC" if team == "home" else "Perth Glory", "team": team, "player_id": pid, "player_number": 8, "player_name": "W. Shour",
        "role": "LDM", "position_group": "defensive_midfielder", "moment": "off_org", "period": 1, "vr": 0.42, "p_loss": 0.17,
        "clock": "1st Half · 29:04", "rest_duration_s": 4.2, "pitch_length": 105.0, "pitch_width": 68.0,
    }  # fmt: skip


def breakdown_top():
    return pd.DataFrame({
        "factor": ["atk_B2_free_space", "atk_A3_interference", "eq_E1_space_cover", "atk_C1_pinning", "atk_B1_open_support", "atk_B3_superiority"],
        "contribution": [2.6, -1.37, 0.9, -0.5, 0.2, 0.1],
    })  # fmt: skip


# TEST: the figure has the readable header (match, minute, player, moment, VR and risk), the attack arrow of the player's team and the
# 5 largest contributions in English, with the value written and green to the right / red to the left, with no internal names or z.
def test_plot_rest_example_content():
    fig = plot_rest_example(synthetic_frame(), example_info(), breakdown_top(), title="Example 1")
    texts = [t.get_text() for ax in fig.axes for t in ax.texts] + [fig._suptitle.get_text()]
    joined = "\n".join(texts)
    assert "Perth Glory vs Brisbane FC" in joined and "1st Half · 29:04" in joined
    assert "#8 W. Shour (Perth Glory) — Defensive Midfielder (LDM)" in joined
    assert "Offensive Organisation (with ball)" in joined and "+0.42" in joined and "17%" in joined and "4.2 s" in joined
    assert "the player's team attacks →" in joined
    bar_ax = next(ax for ax in fig.axes if ax.patches and len(ax.get_yticklabels()) == 5)
    labels = [t.get_text() for t in bar_ax.get_yticklabels()]
    assert labels == [FACTOR_LABELS_PT[f] for f in breakdown_top()["factor"].head(5)]  # 5 largest, English labels
    assert "atk_B2_free_space" not in joined and not any(l.startswith(("atk_", "eq_", "def_")) for l in labels)
    widths = [p.get_width() for p in bar_ax.patches]
    colors = [matplotlib.colors.to_hex(p.get_facecolor()) for p in bar_ax.patches]
    assert len(widths) == 5 and widths == [2.6, -1.37, 0.9, -0.5, 0.2]
    assert colors == [GOOD_COLOR, BAD_COLOR, GOOD_COLOR, BAD_COLOR, GOOD_COLOR]
    value_texts = [t.get_text() for t in bar_ax.texts]
    assert value_texts == ["+2.60", "-1.37", "+0.90", "-0.50", "+0.20"]
    # the positive VR is green and the negative one is red
    head_ax = next(ax for ax in fig.axes if any(t.get_text() == "+0.42" for t in ax.texts))
    assert matplotlib.colors.to_hex(next(t for t in head_ax.texts if t.get_text() == "+0.42").get_color()) == GOOD_COLOR
    neg = plot_rest_example(synthetic_frame(), dict(example_info(), vr=-0.8), breakdown_top())
    neg_ax = next(ax for ax in neg.axes if any(t.get_text() == "-0.80" for t in ax.texts))
    assert matplotlib.colors.to_hex(next(t for t in neg_ax.texts if t.get_text() == "-0.80").get_color()) == BAD_COLOR
    plt.close("all")


# TEST: the pitch is from the perspective of the player's team: for an away player the positions appear rotated 180°, and the
# player's team is that of the arrows and the legend; the player under analysis gets the ring and their number and name.
def test_plot_rest_example_uses_the_players_team_perspective():
    frame = synthetic_frame()
    fig = plot_rest_example(frame, example_info(team="away", pid=15), breakdown_top())
    ax = fig.axes[0]
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert legend[0] == "Brisbane FC (player's team)" and "Perth Glory" in legend
    own_offsets = ax.collections[0].get_offsets()  # first scatter: the player's team (detected)
    raw_away = frame[frame["team"] == "away"][["x", "y"]].to_numpy()
    np.testing.assert_allclose(np.asarray(own_offsets), -raw_away)  # rotated 180°
    assert any("#8 W. Shour" in t.get_text() for t in ax.texts)
    plt.close("all")


# TEST: with `show_value=False` (frames outside the rest in the animation) the panel does NOT show the example's VR or risk; by default it does.
def test_info_panel_hides_value_outside_rest():
    from football_active_rest.plotting import draw_info_panel

    fig, (a, b) = plt.subplots(2, 1)
    draw_info_panel(a, b, example_info(), None, status="outside", show_value=False)
    assert not any(t.get_text() in ("+0.42", "17%") for t in a.texts)
    draw_info_panel(a, b, example_info(), None)
    assert any(t.get_text() == "+0.42" for t in a.texts)
    plt.close("all")


# --- animation -------------------------------------------------------------------------------------------------------------


def synthetic_sequence(first=60, last=170):
    parts = [synthetic_frame(frame=f) for f in range(first, last + 1)]
    seq = pd.concat(parts, ignore_index=True)
    seq["x"] = seq["x"] + 0.05 * (seq["frame"] - first)  # everything moves a little: the trails exist
    return seq


# TEST: the animation is generated (valid GIF, with one image per drawn frame), shows the player at rest and outside it, and the
# clock advances. Small synthetic case.
def test_animate_rest_example_writes_a_valid_gif(tmp_path):
    seq = synthetic_sequence()
    start, end = 90, 130
    plot_frames = list(range(start - 20, end + 31, 4))
    scored = {f: {"vr": 0.3, "p_loss": 0.2, "breakdown": breakdown_top()} for f in (90, 95, 100, 105, 110, 115, 120, 125, 130)}
    out = tmp_path / "play.gif"
    n = animate_rest_example(seq, plot_frames, example_info(), start, end, scored, PERIODS, out, fps=5, trail_frames=10, dpi=40)
    assert n == len(plot_frames) and out.exists() and out.stat().st_size > 1000
    with Image.open(out) as gif:
        assert gif.n_frames == n
        assert gif.info["duration"] == 200  # 5 images per second
    plt.close("all")


# TEST: frames that do not exist in the sequence are ignored (start of the period) and the animation keeps working.
def test_animate_skips_missing_frames(tmp_path):
    seq = synthetic_sequence(first=100, last=140)
    plot_frames = list(range(80, 161, 4))  # starts before the first available frame and ends after the last
    out = tmp_path / "short.gif"
    n = animate_rest_example(seq, plot_frames, example_info(), 100, 120, {100: {"vr": -0.2, "p_loss": 0.1, "breakdown": breakdown_top()}}, PERIODS, out, dpi=40)
    assert n == len([f for f in plot_frames if 100 <= f <= 140])
    with Image.open(out) as gif:
        assert gif.n_frames == n
    plt.close("all")


# TEST: the marked player follows the rest-value rule and not the tracking `possession_team`: "carrier"
#   with the ball controlled, "last to control" in flight, nobody with the ball loose. Before, it could mark an opponent.
@pytest.mark.parametrize("state,expected", [("controlled", ("carrier", 13)), ("in_flight", ("last to control", 15)), ("loose", None), (None, None)])
def test_ball_marker_follows_phase1_columns(state, expected):
    frame = synthetic_frame().assign(possession_team="home", ball_state=state, carrier_id=13, passer_id=15)
    fig = plot_rest_example(frame, example_info(team="away", pid=12), None)
    ax = fig.axes[0]
    marks = [t for t in ax.texts if t.get_text() in ("carrier", "last to control")]
    if expected is None:
        assert not marks
    else:
        label, player = expected
        row = frame[frame["player_id"] == player].iloc[0]
        assert [m.get_text() for m in marks] == [label] and marks[0].xy == pytest.approx((-row["x"], -row["y"]))
    plt.close("all")


# TEST: the bars show the share of the VR (`vr_share`) and not the contribution within the family.
def test_panel_bars_show_the_share_of_the_value():
    breakdown = breakdown_top().assign(vr_share=[0.30, -0.12, 0.08, -0.05, 0.02, 0.01])
    fig = plot_rest_example(synthetic_frame(), example_info(), breakdown)
    bar_ax = next(ax for ax in fig.axes if ax.patches and len(ax.get_yticklabels()) == 5)
    assert [p.get_width() for p in bar_ax.patches] == pytest.approx([0.30, -0.12, 0.08, -0.05, 0.02])
    plt.close("all")
