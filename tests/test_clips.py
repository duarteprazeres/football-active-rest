"""Synthetic tests of the public clips: selection (respects n), still image, animation, and the missing-extra message."""
import sys

import numpy as np
import pandas as pd
import pytest

from football_active_rest.clips import CATEGORIES, POSITION_LABELS, STEPS, animate_rest_clip, gif_static_differences, plot_rest_clip, select_clips
from football_active_rest.profile import POSITIONS


def rest(match, player, moment="def_org", excess=1.0, klass="reposition", inconclusive=False, signal=0.0, run_dv=-0.1, run_ratio=np.nan, start=0, detected=1.0):
    return {
        "match_id": match, "player_id": player, "period": 1, "rest_start": start, "team": "home", "class": klass, "peak_moment": moment, "peak_frame": 150 + start,
        "run_frame": 160 + start, "excess": excess, "inconclusive": inconclusive, "peak_signal_m": signal, "run_dv": run_dv, "run_ratio": run_ratio,
        "frac_detected": detected, "mean_conf": 1.0, "duration": 4.2, "position_group": "full_back",
    }  # fmt: skip


def pool() -> pd.DataFrame:
    rows = [rest(1 + k % 4, 10 + k, excess=float(k), start=10 * k) for k in range(8)]  # reposition, excess 0..7
    rows += [rest(1 + k % 4, 30 + k, moment="off_org", excess=-1.0 - k, klass="well_positioned", start=10 * k) for k in range(4)]
    rows += [rest(5, 50, excess=0.4, inconclusive=True, signal=0.9), rest(6, 51, excess=0.2, inconclusive=True, signal=1.7, moment="off_trans")]
    rows += [rest(7, 60 + k, moment="off_trans", excess=0.1, run_dv=0.5, run_ratio=1.0 + k) for k in range(3)]
    rows += [rest(8, 70, excess=99.0, detected=0.5)]  # badly seen: never chosen
    return pd.DataFrame(rows)


def tracking(period=1, first=100, last=320) -> pd.DataFrame:
    """3 home players (ids 1-3) and 3 away (4-6), moving slowly; the ball near player 2. Home attacks +x."""
    rows = []
    for frame in range(first, last + 1):
        for pid, team, x0, y0 in ((1, "home", -30, -15), (2, "home", -20, 0), (3, "home", -10, 15), (4, "away", 10, -15), (5, "away", 20, 0), (6, "away", 30, 15)):
            rows.append({"match_id": 7, "frame": frame, "period": period, "player_id": pid, "team": team, "x": x0 + 0.03 * (frame - first), "y": y0, "ball_x": -18.0 + 0.03 * (frame - first), "ball_y": 1.0})
    return pd.DataFrame(rows)


def ghosts_for(frames: pd.DataFrame, frame: int, pid: int = 2) -> dict:
    here = frames[(frames["frame"] == frame) & (frames["player_id"] == pid)].iloc[0]
    t = np.linspace(0.0, 1.0, STEPS + 1)[:, None]
    start = np.array([here["x"], here["y"]])
    return {
        "pause": start + t * np.array([4.0, -3.0]), "run": start + t**2 * np.array([14.0, 6.0]), "chaser": start + np.array([3.0, 3.0]) + t * np.array([4.0, 2.0]),
    }  # fmt: skip


# --- selection -------------------------------------------------------------------------------------------------------


def test_select_respects_n_and_orders_by_the_category_score():
    top = select_clips(pool(), n=3, category="reposition")
    assert len(top) == 3 and top["excess"].tolist() == [7.0, 6.0, 5.0] and (top["category"] == "reposition").all()
    assert len(select_clips(pool(), n=1, category="reposition")) == 1
    assert len(select_clips(pool(), n=50, category="reposition")) == 13  # never more than exist (8 + 2 inconclusive + 3 run; the badly seen one is out)


def test_select_summary_gives_one_per_category_and_at_most_n():
    summary = select_clips(pool(), n=5)
    assert summary["category"].tolist() == list(CATEGORIES)
    assert len(select_clips(pool(), n=2)) == 2
    assert summary.loc[summary["category"] == "well_positioned", "excess"].iloc[0] == -4.0  # the most clearly right
    assert summary.loc[summary["category"] == "inconclusive", "peak_signal_m"].iloc[0] == 1.7
    assert summary.loc[summary["category"] == "run_opportunity", "run_ratio"].iloc[0] == 3.0


def test_select_filters_by_player_moment_match_and_side():
    assert select_clips(pool(), player=12, category="reposition")["player_id"].tolist() == [12]
    only = select_clips(pool(), moment="off_trans", category="inconclusive")
    assert only["player_id"].tolist() == [51] and only["side"].tolist() == ["attack"]
    assert set(select_clips(pool(), match=[1, 2], category="reposition")["match_id"]) <= {1, 2}
    assert select_clips(pool(), player=999).empty


def test_select_max_per_match_and_quality_filter():
    capped = select_clips(pool(), n=10, category="reposition", max_per_match=1)
    assert capped["match_id"].is_unique and len(capped) == 7  # one per match, 7 matches
    assert 70 not in select_clips(pool(), n=50, category="reposition")["player_id"].tolist()
    assert 70 in select_clips(pool(), n=50, category="reposition", min_detected=0.4)["player_id"].tolist()


def test_select_clip_frame_is_the_run_frame_for_run_opportunities_only():
    run = select_clips(pool(), n=1, category="run_opportunity").iloc[0]
    assert run["clip_frame"] == run["run_frame"]
    reposition = select_clips(pool(), n=1, category="reposition").iloc[0]
    assert reposition["clip_frame"] == reposition["peak_frame"]


def test_select_is_deterministic_on_ties_and_validates_arguments():
    tied = pd.DataFrame([rest(1, 5, excess=1.0, start=20), rest(1, 4, excess=1.0, start=10), rest(2, 3, excess=1.0)])
    assert select_clips(tied, n=3, category="reposition")["match_id"].tolist() == [1, 1, 2]
    assert select_clips(tied.iloc[::-1], n=3, category="reposition")[["match_id", "player_id"]].values.tolist() == [[1, 4], [1, 5], [2, 3]]
    with pytest.raises(ValueError, match="n must"):
        select_clips(pool(), n=0)
    with pytest.raises(ValueError, match="category"):
        select_clips(pool(), category="best")
    with pytest.raises(ValueError, match="moment"):
        select_clips(pool(), moment="corner")
    with pytest.raises(ValueError, match="class"):
        select_clips(pool().drop(columns="class"))


def test_position_labels_cover_the_position_groups():
    assert set(POSITION_LABELS) == set(POSITIONS)


# --- drawing -----------------------------------------------------------------------------------------------------------


@pytest.fixture
def drawing():
    pytest.importorskip("matplotlib")
    pytest.importorskip("PIL")
    frames = tracking()
    chosen = pd.DataFrame([rest(7, 2, excess=2.0, inconclusive=True, signal=0.8)])
    chosen["category"], chosen["clip_frame"] = "reposition", 160
    return frames, chosen.iloc[0]


def test_png_and_gif_are_written_with_a_single_palette(drawing, tmp_path):
    from PIL import Image

    frames, row = drawing
    kwargs = {"ghosts": ghosts_for(frames, 160), "names": {2: "A. Player"}, "numbers": {1: 4, 2: 8, 3: 6, 4: 9, 5: 10, 6: 11}, "teams": {"home": "Blues", "away": "Reds"}}
    png = tmp_path / "out" / "clip.png"
    figure = plot_rest_clip(row, frames, png, **kwargs)
    assert png.is_file() and png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(figure.axes) >= 4  # pitch, clock, panel, legend, minimap, speed bar
    gif = animate_rest_clip(row, frames, tmp_path / "out" / "clip.gif", **kwargs)
    image = Image.open(gif)
    assert image.size == (1440, 900) and image.n_frames == 15 + STEPS + 1  # 1.5 s before + 3 s; the final pause is the last frame held (identical frames are merged)
    total_ms = 0
    for k in range(image.n_frames):
        image.seek(k)
        total_ms += image.info["duration"]
    assert total_ms == (15 + STEPS + 1 + 15) * 100
    checks = gif_static_differences(gif)
    assert (checks["speed_bar"], checks["legend"], checks["panel"]) == (0, 0, 0)


def test_texts_follow_the_category_and_the_seal(drawing):
    frames, row = drawing
    figure = plot_rest_clip(row, frames, ghosts=ghosts_for(frames, 160))
    texts = {t.get_text() for ax in figure.axes for t in ax.texts}
    assert {"REPOSITION", "INCONCLUSIVE", "WHILE RESTING"} <= texts
    assert any("Spatial reading by the model" in t for t in texts)  # defensive note
    well = row.copy()
    well["class"], well["category"], well["inconclusive"] = "well_positioned", "well_positioned", False
    texts = {t.get_text() for ax in plot_rest_clip(well, frames).axes for t in ax.texts}
    assert "WELL POSITIONED" in texts and "INCONCLUSIVE" not in texts


def test_clip_without_ghosts_and_attacking_run_clip(drawing):
    frames, row = drawing
    plot_rest_clip(row, frames)  # what the player did, verdict and mini-map only
    attack = row.copy()
    attack["peak_moment"], attack["category"], attack["clip_frame"], attack["run_dv"] = "off_trans", "run_opportunity", 170, 0.6
    texts = {t.get_text() for ax in plot_rest_clip(attack, frames, ghosts=ghosts_for(frames, 170)).axes for t in ax.texts}
    assert "More dangerous space" in texts and not any("Spatial reading" in t for t in texts)


def test_away_team_is_drawn_in_its_own_view(drawing):
    frames, row = drawing
    away = row.copy()
    away["player_id"], away["team"] = 5, "away"
    figure = plot_rest_clip(away, frames, teams={"home": "Blues", "away": "Reds"})
    assert any("Reds (blue)" in t.get_text() for t in figure.texts)


def test_bad_inputs_fail_with_clear_messages(drawing):
    frames, row = drawing
    with pytest.raises(ValueError, match="shape"):
        plot_rest_clip(row, frames, ghosts={"pause": np.zeros((5, 2))})
    with pytest.raises(ValueError, match="unknown ghost"):
        plot_rest_clip(row, frames, ghosts={"walk": np.zeros((STEPS + 1, 2))})
    missing = row.copy()
    missing["player_id"] = 99
    with pytest.raises(ValueError, match="not in the tracking"):
        plot_rest_clip(missing, frames)
    with pytest.raises(ValueError, match="lacks the column"):
        plot_rest_clip(row, frames.drop(columns="ball_x"))
    with pytest.raises(ValueError, match="3 s after"):
        plot_rest_clip({**row, "clip_frame": 319}, frames)


def test_missing_extra_gives_an_install_hint(drawing, monkeypatch):
    frames, row = drawing
    monkeypatch.setitem(sys.modules, "PIL", None)
    with pytest.raises(ImportError, match=r"football-active-rest\[plot\]"):
        plot_rest_clip(row, frames)


def test_real_line_only_for_an_inconclusive_verdict_at_its_own_peak(drawing):
    frames, row = drawing
    at_peak = row.copy()
    at_peak["clip_frame"] = 150  # equals peak_frame
    texts = {t.get_text() for ax in plot_rest_clip(at_peak, frames, ghosts=ghosts_for(frames, 150)).axes for t in ax.texts}
    assert "real line 3 s later" in texts
    elsewhere = {t.get_text() for ax in plot_rest_clip(row, frames, ghosts=ghosts_for(frames, 160)).axes for t in ax.texts}
    assert "real line 3 s later" not in elsewhere  # the signal belongs to the peak, not to this frame
    firm = at_peak.copy()
    firm["inconclusive"] = False
    assert "real line 3 s later" not in {t.get_text() for ax in plot_rest_clip(firm, frames, ghosts=ghosts_for(frames, 150)).axes for t in ax.texts}
