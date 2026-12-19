"""Highlights of a match: pick the most telling rests and draw them as a still image (PNG) or an animation (GIF).

The look (style A): the pitch zoomed on the player, the real trace as a dashed black line,
the model's suggestions ("ghosts": best place to rest and best run) coloured by speed, a faded marker that chases the
ghost when there is one, a full-pitch mini-map, three plain-language cards and an INCONCLUSIVE seal when the verdict is not
firm. A GIF uses a single palette for the whole animation, so no pixel of the still zones (legend, panel, speed bar) changes.

Three functions are public: ``select_clips`` (which rests to show), ``plot_rest_clip`` (PNG) and ``animate_rest_clip`` (GIF).
Drawing needs the optional extra ``plot`` (matplotlib and Pillow): ``pip install football-active-rest[plot]``.
The ghosts are inputs (``ghosts=``), so that clips work with any source of suggestions; without them a clip shows what
the player did, the verdict and the mini-map.
"""
from __future__ import annotations

import textwrap
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from football_active_rest.config import DEFAULT_PITCH_LENGTH_M, DEFAULT_PITCH_WIDTH_M, MOMENTS
from football_active_rest.defaults import load_defaults
from football_active_rest.plotting import draw_pitch
from football_active_rest.summary import class_of, side_of

__all__ = ["CATEGORIES", "animate_rest_clip", "gif_static_differences", "plot_rest_clip", "select_clips"]

#: What a highlight can show: rests with a better place to rest, rests that were well positioned, rests whose verdict is not
#: firm (INCONCLUSIVE), and rests in which setting off would have paid.
CATEGORIES = ("reposition", "well_positioned", "inconclusive", "run_opportunity")
REST_KEYS = ["match_id", "player_id", "period", "rest_start"]
STEP_S, LEAD_FRAMES, STEPS, END_HOLD = 0.1, 15, 30, 15  # 1.5 s before, 3.0 s of the horizon, 1.5 s of pause at the end
MOMENT_LABELS = {
    "off_org": "Attacking organisation (with ball)", "def_org": "Defensive organisation (no ball)",
    "off_trans": "Attacking transition", "def_trans": "Defensive transition",
}  # fmt: skip
POSITION_LABELS = {
    "centre_back": "Centre-back", "full_back": "Full-back", "defensive_midfielder": "Defensive midfielder",
    "central_midfielder": "Central / attacking midfielder", "winger": "Winger", "centre_forward": "Centre-forward",
}  # fmt: skip
DEFENCE_NOTE = "Spatial reading by the model, not a firm recommendation to the coach."
RUN_NOTE = "Informative reading, not a verdict."
BIAS_NOTE = ("Note: teammates reacted to the real player,", "not to the ghost.")
EFFORT_KMH, EFFORT_LABELS = (15.0, 20.0), ("light", "moderate", "hard")
# colours of the style
OWN, OPP, GOLD, AMBER = "#1f4e9a", "#e8590c", "#e3a812", "#b86b00"
GOOD, BAD, GREY = "#1b7a2f", "#b22222", "#5f6670"
CARD, CARD_EDGE, WARN_FACE, WARN_EDGE = "#f5f6f8", "#d9dde3", "#fff3da", "#e29a12"
GRASS, FADED_ALPHA, PLAYER_SIZE = "#eef3ea", 0.38, 400
SPEED_MAX_KMH, SPEED_MAP = 30.0, "plasma"
WIDTHS = {"pause": 7.0, "run": 3.5}
FIG_SIZE, PNG_DPI, GIF_DPI = (16.0, 10.0), 100, 90
# fixed positions, as a fraction of the figure: [left, bottom, width, height]
PITCH_BOX = (0.008, 0.335, 0.620, 0.620)
CLOCK_BOX = (0.008, 0.960, 0.205, 0.034)
MINI_BOX = (0.006, 0.006, 0.338, 0.318)
LEGEND_BOX = (0.356, 0.006, 0.274, 0.318)
SPEED_BOX = (0.372, 0.047, 0.225, 0.016)
PANEL_BOX = (0.642, 0.006, 0.352, 0.988)
PITCH_RATIO = PITCH_BOX[2] * FIG_SIZE[0] / (PITCH_BOX[3] * FIG_SIZE[1])
LABEL_PX, LABEL_PAD_M = (125.0, 30.0), 1.3
# every text size is multiplied by TEXT_SCALE (1 = the default look of the clips; a bigger value makes a picture legible when it is
# shown small, e.g. in a README). The legend notes sit at NOTE_Y and the speed-bar caption at SPEED_LABEL_Y (legend axes fractions).
TEXT_SCALE = 1.0
NOTE_Y, SPEED_LABEL_Y = (0.335, 0.290), 0.215
NB = " "
_PERIOD_OFFSET_MIN = {1: 0, 2: 45, 3: 90, 4: 105}


# --- optional dependencies -------------------------------------------------------------------------------------------


# Imports matplotlib and Pillow only when a picture is drawn, with a clear message if the extra is missing.
def _libs() -> SimpleNamespace:
    try:
        import matplotlib
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.collections import LineCollection
        from matplotlib.colors import Normalize, to_rgb
        from matplotlib.figure import Figure
        from matplotlib.patches import FancyBboxPatch, Rectangle
        from PIL import Image
    except ImportError as exc:
        raise ImportError("drawing clips needs matplotlib and Pillow: install them with `pip install football-active-rest[plot]`") from exc
    return SimpleNamespace(
        mpl=matplotlib, Agg=FigureCanvasAgg, LineCollection=LineCollection, Normalize=Normalize, to_rgb=to_rgb, Figure=Figure,
        FancyBboxPatch=FancyBboxPatch, Rectangle=Rectangle, Image=Image, cmap=matplotlib.colormaps[SPEED_MAP],
    )  # fmt: skip


# --- selection -------------------------------------------------------------------------------------------------------


def _moment_of(r) -> str:
    """The moment of the verdict (the peak), or the moment the rest started in."""
    for key in ("peak_moment", "moment_onset"):
        if key in r and pd.notna(r[key]):
            return str(r[key])
    return ""


def _is_true(value) -> bool:
    return bool(value) if pd.notna(value) else False


def _rest_value(rests: pd.DataFrame, column: str):
    return rests[column] if column in rests else pd.Series(np.nan, index=rests.index)


def _clip_frame(rests: pd.DataFrame, category: pd.Series) -> pd.Series:
    """The frame a clip is centred on: the best moment to set off for a run opportunity, the peak of the verdict otherwise."""
    start = _rest_value(rests, "rest_start").astype(float)
    peak = _rest_value(rests, "peak_frame").astype(float).where(lambda s: s.notna(), start)
    run = _rest_value(rests, "run_frame").astype(float).where(lambda s: s.notna(), peak)
    return pd.Series(np.where(category == "run_opportunity", run, peak), index=rests.index).round().astype("Int64")


def _category_masks(t: pd.DataFrame) -> dict[str, tuple[pd.Series, pd.Series, bool]]:
    """For each category: who belongs, the score that ranks them and whether a higher score is better."""
    klass = class_of(t)
    run_column = "run_ratio" if "run_ratio" in t else ("run_dv" if "run_dv" in t else None)
    run_gain = _rest_value(t, "run_dv").astype(float) if "run_dv" in t else _rest_value(t, "run_ratio").astype(float)
    inconclusive = t["inconclusive"].fillna(False).astype(bool) if "inconclusive" in t else pd.Series(False, index=t.index)
    excess, signal = _rest_value(t, "excess").astype(float), _rest_value(t, "peak_signal_m").astype(float)
    run_score = _rest_value(t, run_column).astype(float) if run_column else pd.Series(np.nan, index=t.index)
    return {
        "reposition": (klass == "reposition", excess, True),
        "well_positioned": (klass == "well_positioned", excess, False),
        "inconclusive": (inconclusive & klass.notna(), signal, True),
        "run_opportunity": ((run_gain > 0) & run_score.notna(), run_score, True),
    }  # fmt: skip


def select_clips(
    rests: pd.DataFrame, n: int = 5, player=None, moment: str | None = None, category: str | None = None, match=None,
    max_per_match: int | None = None, min_detected: float | None = None, min_confidence: float | None = None,
) -> pd.DataFrame:  # fmt: skip
    """The highlights to show, at most ``n``, from the table of classified rests.

    With ``category`` the best ``n`` rests of that category; without it a summary, the best rest of each category (in the
    order of ``CATEGORIES``, skipping a rest already chosen). ``player`` and ``match`` (a value or a list) and ``moment``
    (``off_org``, ``def_org``, ``off_trans`` or ``def_trans``: the moment of the verdict) narrow the pool first.

    "Best" means: ``reposition``, the largest excess (the most to gain); ``well_positioned``, the smallest excess (the most
    clearly right); ``inconclusive``, the largest signal (how far the suggested place ended behind the real line);
    ``run_opportunity``, the largest gain from running per unit of effort. Ties break by match, player, period and start.

    Only rests the camera saw well are considered (``frac_detected`` and ``mean_conf`` at least the study's 0.9). With
    ``max_per_match`` set, no match supplies more than that many clips (the study's examples use one per match).

    Returns a copy of the rests with the extra columns ``category``, ``side`` (``attack`` or ``defence``) and ``clip_frame``.
    """
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    if category is not None and category not in CATEGORIES:
        raise ValueError(f"unknown category {category!r}; choose one of {CATEGORIES}")
    if moment is not None and moment not in MOMENTS:
        raise ValueError(f"unknown moment {moment!r}; choose one of {MOMENTS}")
    missing = {"player_id", "class"} - set(rests.columns)
    if missing:
        raise ValueError(f"rests lacks the column(s) {sorted(missing)}")
    rule = load_defaults()["clip_selection"]
    min_detected = rule["min_frac_detected"] if min_detected is None else min_detected
    min_confidence = rule["min_mean_conf"] if min_confidence is None else min_confidence

    t = rests.copy()
    ok = pd.Series(True, index=t.index)
    if "frac_detected" in t:
        ok &= t["frac_detected"].astype(float) >= min_detected
    if "mean_conf" in t:
        ok &= t["mean_conf"].astype(float) >= min_confidence
    for column, wanted in (("player_id", player), ("match_id", match)):
        if wanted is not None:
            if column not in t:
                raise ValueError(f"rests lacks the column {column!r} needed to filter by it")
            ok &= t[column].isin(list(np.atleast_1d(wanted)))
    t["side"] = side_of(t)
    peak = _rest_value(t, "peak_moment").astype(object)
    if moment is not None:
        peak = peak.where(peak.notna(), _rest_value(t, "moment_onset").astype(object))
        ok &= peak == moment
    t = t[ok & t["side"].notna()]
    masks = _category_masks(t)
    keys = [k for k in REST_KEYS if k in t]
    chosen: list[pd.DataFrame] = []
    taken: set[tuple] = set()
    for name in (category,) if category else CATEGORIES:
        belongs, score, higher_is_better = masks[name]
        pool = t[belongs].assign(_score=score[belongs]).dropna(subset=["_score"])
        pool = pool.sort_values(["_score", *keys], ascending=[not higher_is_better, *[True] * len(keys)], kind="stable")
        if max_per_match is not None and "match_id" in pool:
            pool = pool.groupby("match_id", sort=False).head(max_per_match)
        if not category:
            pool = pool[np.array([tuple(r) not in taken for r in pool[keys].itertuples(index=False)], dtype=bool)]
        pool = pool.head(1 if not category else n).assign(category=name)
        taken.update(tuple(r) for r in pool[keys].itertuples(index=False))
        chosen.append(pool)
    out = pd.concat(chosen).drop(columns="_score").head(n).reset_index(drop=True)
    out["clip_frame"] = _clip_frame(out, out["category"])
    return out


# --- the scene ---------------------------------------------------------------------------------------------------------


def _row(rest) -> dict:
    if isinstance(rest, pd.DataFrame):
        if len(rest) != 1:
            raise ValueError(f"expected a single rest, got a table with {len(rest)} rows")
        rest = rest.iloc[0]
    row = dict(rest)
    for column in ("player_id", "period", "class"):
        if column not in row:
            raise ValueError(f"the rest lacks {column!r}")
    if "category" not in row:
        row["category"] = "well_positioned" if class_of(pd.DataFrame([row])).iloc[0] == "well_positioned" else "reposition"
    if "clip_frame" not in row or pd.isna(row["clip_frame"]):
        row["clip_frame"] = _clip_frame(pd.DataFrame([row]), pd.Series([row["category"]])).iloc[0]
    if pd.isna(row["clip_frame"]):
        raise ValueError("the rest has no frame to draw (needs clip_frame, peak_frame or rest_start)")
    return row


def _ghost_arrays(ghosts: dict | None) -> dict:
    out = {}
    for name, positions in (ghosts or {}).items():
        if name not in ("pause", "run", "chaser"):
            raise ValueError(f"unknown ghost {name!r}; use 'pause', 'run' or 'chaser'")
        pos = np.asarray(positions, dtype=float)
        if pos.shape != (STEPS + 1, 2) or not np.isfinite(pos).all():
            raise ValueError(f"ghost {name!r} must be a finite array of shape ({STEPS + 1}, 2): one point every {STEP_S} s from the clip frame to 3 s later")
        vel = np.gradient(pos, STEP_S, axis=0)
        out[name] = {"pos": pos, "vel": vel, "top_kmh": float(np.hypot(vel[:, 0], vel[:, 1]).max() * 3.6)}
    return out


def _scene(rest, frames: pd.DataFrame, ghosts, names, numbers, teams, pitch) -> dict:
    r = _row(rest)
    pid, period, frame = int(r["player_id"]), int(r["period"]), int(r["clip_frame"])
    need = {"frame", "period", "player_id", "team", "x", "y", "ball_x", "ball_y"}
    if need - set(frames.columns):
        raise ValueError(f"frames lacks the column(s) {sorted(need - set(frames.columns))}")
    f = frames
    if "match_id" in f and "match_id" in r and pd.notna(r["match_id"]):
        f = f[f["match_id"] == r["match_id"]]
    span = f[(f["period"] == period) & (f["frame"] >= frame - LEAD_FRAMES) & (f["frame"] <= frame + STEPS)]
    here = span[span["frame"] == frame]
    if pid not in set(here["player_id"]):
        raise ValueError(f"player {pid} is not in the tracking at frame {frame} of period {period}")
    first = int(span["frame"].min())
    index = range(first, frame + STEPS + 1)
    team = str(r["team"]) if pd.notna(r.get("team", np.nan)) else str(here.loc[here["player_id"] == pid, "team"].iloc[0])
    sign = 1.0 if team == "home" else -1.0  # the team's own view: it attacks towards +x
    ids = sorted(here["player_id"].unique())
    by_player = {p: g.set_index("frame") for p, g in span.groupby("player_id")}
    real = np.stack([sign * by_player[p].reindex(index)[["x", "y"]].to_numpy(float) for p in ids], axis=1)
    ball = sign * span.drop_duplicates("frame").set_index("frame").reindex(index)[["ball_x", "ball_y"]].to_numpy(float)
    me = ids.index(pid)
    lead = frame - first
    if not np.isfinite(real[lead:, me]).all():
        raise ValueError(f"the tracking of player {pid} does not cover the 3 s after frame {frame}")
    own = np.array([str(here.loc[here["player_id"] == p, "team"].iloc[0]) == team for p in ids])
    teams = teams or {}
    clock_s = (frame - int(f.loc[f["period"] == period, "frame"].min())) / 10.0
    minutes = int(_PERIOD_OFFSET_MIN.get(period, 0) + clock_s // 60)
    pitch_length, pitch_width = pitch or (DEFAULT_PITCH_LENGTH_M, DEFAULT_PITCH_WIDTH_M)
    return {
        "row": r, "pid": pid, "team": team, "attacking": _moment_of(r).startswith("off"),
        "ids": ids, "me": me, "own": own, "real": real, "ball": ball, "lead": lead, "frame": frame,
        "numbers": [str((numbers or {}).get(p, "")) for p in ids], "ghosts": _ghost_arrays(ghosts),
        "name": (names or {}).get(pid, f"Player {pid}"), "number": str((numbers or {}).get(pid, "")),
        "own_name": teams.get(team, "Home" if team == "home" else "Away"), "opp_name": teams.get("away" if team == "home" else "home", "Away" if team == "home" else "Home"),
        "clock": f"{minutes:02d}:{int(clock_s % 60):02d}", "length": float(pitch_length), "width": float(pitch_width),
    }  # fmt: skip


def _highlight(s: dict) -> str | None:
    """The ghost drawn in full: the run for a run opportunity, the pause otherwise."""
    wanted = "run" if s["row"]["category"] == "run_opportunity" else "pause"
    shown = [k for k in ("pause", "run") if k in s["ghosts"]]
    return wanted if wanted in shown else (shown[0] if shown else None)


def _real_line(s: dict) -> float | None:
    """The real line 3 s later, only when the verdict is INCONCLUSIVE and the pause ghost is the one of the verdict's peak.

    The signal is how far the end of the suggested pause ended past that line (offside when attacking, behind the teammates
    when defending), so the line is recovered from the end of the ghost and the signal.
    """
    r = s["row"]
    if "pause" not in s["ghosts"] or not _is_true(r.get("inconclusive", False)):
        return None
    signal, peak = r.get("peak_signal_m", np.nan), r.get("peak_frame", np.nan)
    if not (np.isfinite(signal) and signal > 0 and pd.notna(peak) and int(peak) == s["frame"]):
        return None
    end = s["ghosts"]["pause"]["pos"][-1, 0]
    return float(end - signal if s["attacking"] else end + signal)


def _window(s: dict) -> tuple[float, float, float, float]:
    mine = s["real"][:, s["me"]]
    parts = [mine[np.isfinite(mine).all(axis=1)], *[g["pos"] for g in s["ghosts"].values()]]
    line = _real_line(s)
    if line is not None and abs(line - mine[s["lead"], 0]) < 25:
        parts.append(np.array([[line, mine[s["lead"], 1]]]))
    pts = np.concatenate(parts)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    centre = (lo + hi) / 2
    half_x = max(23.0, (hi[0] - lo[0]) / 2 + 8)
    half_y = max(16.0, (hi[1] - lo[1]) / 2 + 6)
    half_x = max(half_x, half_y * PITCH_RATIO)
    half_y = max(half_y, half_x / PITCH_RATIO)
    return centre[0] - half_x, centre[0] + half_x, centre[1] - half_y, centre[1] + half_y


# --- text of the panel (no jargon) -------------------------------------------------------------------------------------


def _fs(size: float) -> float:
    """A font size under the current ``TEXT_SCALE``."""
    return size * TEXT_SCALE


def _num(x: float, digits: int = 0) -> str:
    return f"{x:.{digits}f}"


def _where_to(s: dict) -> str:
    """Where the suggested place is, compared with where the player ended up (team's view: +x ahead, +y to the left)."""
    dx, dy = s["ghosts"]["pause"]["pos"][-1] - s["real"][-1, s["me"]]
    parts = []
    if abs(dx) >= 1.5:
        parts.append("further forward" if dx > 0 else "further back")
    if abs(dy) >= 1.5:
        parts.append("further left" if dy > 0 else "further right")
    return "a step from where the player ended up" if not parts else f"about {np.hypot(dx, dy):.0f}{NB}m {' and '.join(parts)} than where the player ended up"


def _signal_text(metres: float, attacking: bool) -> str:
    if attacking:
        return f"In the real game, 3{NB}s later, the suggested place was {_num(metres, 1)}{NB}m offside."
    return f"In the real game the teammates ended further forward: the suggested place would be {_num(metres, 1)}{NB}m behind them."


def _verdict(s: dict) -> tuple[str, str | None]:
    r = s["row"]
    move_up = class_of(pd.DataFrame([r])).iloc[0] == "reposition"
    inconclusive = _is_true(r.get("inconclusive", False))
    signal = r.get("peak_signal_m", np.nan)
    warning = _signal_text(float(signal), s["attacking"]) + " So the verdict is not firm." if inconclusive and pd.notna(signal) and np.isfinite(signal) else None
    if r["category"] == "run_opportunity":
        judged = "There was a better place to rest." if move_up else "Resting was fine: there was no clearly better place."
        return f"{judged} This image shows the best moment to set off.", warning
    if not move_up:
        return "Well positioned: there was no clearly better place to rest.", warning
    if "pause" not in s["ghosts"]:
        return "There was a better place to rest.", warning
    lead = "According to the model, it was worth resting" if warning else "It was worth resting"
    effect = "the team would control more dangerous space" if s["attacking"] else "the team would concede less danger"
    return f"{lead} {_where_to(s)}: {effect}.", warning


def _effort(top_kmh: float) -> int:
    return int(top_kmh >= EFFORT_KMH[0]) + int(top_kmh >= EFFORT_KMH[1])


def _run_card(s: dict) -> dict | None:
    r = s["row"]
    gain = r.get("run_dv", np.nan)
    gain = r.get("run_ratio", np.nan) if pd.isna(gain) else gain
    if pd.isna(gain):
        return None
    if gain <= 0:
        return {"headline": "Setting off brought no gain", "reference": "No run improved the position.", "gauge": None}
    out = {"headline": "More dangerous space" if s["attacking"] else "Less danger conceded", "reference": "compared with the best place to rest", "gauge": None}
    if "run" in s["ghosts"]:
        top = s["ghosts"]["run"]["top_kmh"]
        level = _effort(top)
        out["gauge"] = (level, f"{EFFORT_LABELS[level].capitalize()} effort · {_num(top, 1)}{NB}km/h")
    return out


# --- drawing blocks ----------------------------------------------------------------------------------------------------


class _Cards:
    """Writes the side panel from top to bottom, in cards."""

    def __init__(self, ax, libs):
        self.ax, self.libs, self.y = ax, libs, 1.0
        self.height = PANEL_BOX[3] * FIG_SIZE[1]
        self.aspect = (PANEL_BOX[2] * FIG_SIZE[0]) / self.height
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    def line_height(self, size: float) -> float:
        return size * 1.5 / 72.0 / self.height

    def text(self, text: str, size: float = 13.0, bold: bool = False, colour: str = "black", wrap: int = 50, after: float = 0.006, x: float = 0.05):
        size = _fs(size)
        for line in textwrap.wrap(text, max(1, int(wrap / TEXT_SCALE))) or [""]:
            self.ax.text(x, self.y, line, fontsize=size, weight="bold" if bold else "normal", color=colour, va="top", zorder=3)
            self.y -= self.line_height(size)
        self.y -= after

    def box(self, top: float, bottom: float, face: str, edge: str, x: float = 0.01, width: float = 0.98, zorder: float = 1.0):
        self.ax.add_patch(self.libs.FancyBboxPatch((x, bottom), width, top - bottom, boxstyle="round,pad=0,rounding_size=0.018", mutation_aspect=self.aspect, facecolor=face, edgecolor=edge, linewidth=1.2, zorder=zorder))

    def card(self, write, gap: float = 0.014):
        top = self.y
        self.y -= 0.014
        write()
        self.y -= 0.006
        self.box(top, self.y, CARD, CARD_EDGE)
        self.y -= gap

    def badge(self, label: str, colour: str):
        height = 0.052
        self.box(self.y, self.y - height, colour, colour, x=0.05, width=0.90, zorder=2.0)
        self.ax.text(0.5, self.y - height / 2, label, fontsize=_fs(21), weight="bold", color="white", ha="center", va="center", zorder=3)
        self.y -= height + 0.016

    def warning(self, text: str):
        top = self.y
        self.y -= 0.009
        start = self.y
        self.text(text, 12.5, wrap=45, after=0.0, x=0.13)
        self.ax.text(0.085, start - 0.002, "⚠", fontsize=_fs(17), color="#9a6500", va="top", ha="center", zorder=3)
        self.y -= 0.006
        self.box(top, self.y, WARN_FACE, WARN_EDGE, x=0.04, width=0.92, zorder=2.0)
        self.y -= 0.012

    def gauge(self, level: int, text: str):  # three steps (light, moderate, hard) with the text beside them
        for k in range(3):
            self.ax.add_patch(self.libs.Rectangle((0.05 + k * 0.058, self.y - 0.018), 0.050, 0.014, facecolor=["#9b8fd0", "#c65f8f", "#e8662f"][level] if k <= level else "#dfe2e7", edgecolor="none", zorder=3))
        self.ax.text(0.245, self.y - 0.011, text, fontsize=_fs(12), va="center", zorder=3)
        self.y -= 0.034


def _panel(ax, s: dict, libs):
    cards, r = _Cards(ax, libs), s["row"]
    sentence, warning = _verdict(s)
    move_up = class_of(pd.DataFrame([r])).iloc[0] == "reposition"
    moment = _moment_of(r)
    duration = r.get("duration", np.nan)
    inconclusive = _is_true(r.get("inconclusive", False))
    tag = f"#{s['number']}  " if s["number"] else ""

    def header():
        cards.text(f"{tag}{s['name']}", 21, True, wrap=30, after=0.002)
        position = POSITION_LABELS.get(str(r.get("position_group", "")), "")
        if position:
            cards.text(position, 13.5, colour=OWN, after=0.010)
        home, away = (s["own_name"], s["opp_name"]) if s["team"] == "home" else (s["opp_name"], s["own_name"])
        cards.text(f"{home} vs {away.replace(' ', NB)}{NB}·{NB}{s['clock']}", 12.5, colour=GREY, wrap=56, after=0.002)  # the clock stays with the last name
        label, rest_of = MOMENT_LABELS.get(moment, moment), (f"rest{NB}of{NB}{_num(float(duration), 1)}{NB}s" if pd.notna(duration) else "")
        joined = f"{label} · {rest_of}" if rest_of else label
        if len(joined) <= int(56 / TEXT_SCALE):
            cards.text(joined, 12.5, colour=GREY, wrap=56, after=0.002)
        else:  # no dot left dangling at the end of a line: the duration goes on its own line
            cards.text(label, 12.5, colour=GREY, wrap=56, after=0.0)
            cards.text(rest_of.capitalize(), 12.5, colour=GREY, wrap=56, after=0.002)

    def verdict():
        cards.text("WHILE RESTING", 10.5, True, GREY, after=0.010)
        cards.badge("REPOSITION" if move_up else "WELL POSITIONED", BAD if move_up else GOOD)
        if inconclusive:
            cards.badge("INCONCLUSIVE", AMBER)
        cards.text(sentence, 15, wrap=42, after=0.012)
        if warning:
            cards.warning(warning)
        if not s["attacking"]:
            cards.text(DEFENCE_NOTE, 11.5, colour=GREY, wrap=56, after=0.006)

    run = _run_card(s)

    def running():
        cards.text("IF THE PLAYER HAD SET OFF", 10.5, True, GREY, after=0.008)
        cards.text(run["headline"], 20, True, wrap=33, after=0.002)
        cards.text(run["reference"], 12.5, colour=GREY, wrap=52, after=0.012)
        if run["gauge"] is not None:
            cards.gauge(*run["gauge"])
        cards.text(RUN_NOTE, 11.5, colour=GREY, wrap=56, after=0.006)

    cards.card(header)
    cards.card(verdict, gap=0.014 if run else 0.0)
    if run:
        cards.card(running, gap=0.0)
    if cards.y < 0:
        warnings.warn(f"the side panel overflows by {-cards.y:.3f}: shorten the player name", stacklevel=3)


def _label_spot(default, size, avoid, box) -> tuple[float, float]:
    """Where to put the «ball N m away» label so that it covers none of the points to protect."""
    default, avoid = np.asarray(default, float), np.asarray(avoid, float).reshape(-1, 2)
    avoid = avoid[np.isfinite(avoid).all(axis=1)]
    w, h = size
    steps = [(i * w * 1.1, j * h * 1.3) for i in range(-3, 4) for j in range(-6, 7)]
    for dx, dy in sorted(steps, key=lambda d: np.hypot(*d)):
        centre = default + (dx, dy)
        inside = box[0] + w / 2 <= centre[0] <= box[1] - w / 2 and box[2] + h / 2 <= centre[1] <= box[3] - h / 2
        if inside and not (np.abs(avoid - centre) <= (w / 2 + LABEL_PAD_M, h / 2 + LABEL_PAD_M)).all(axis=1).any():
            return float(centre[0]), float(centre[1])
    return float(default[0]), float(default[1])


def _inside(box, p, pad: float = 0.8) -> bool:
    return bool(box[0] + pad <= p[0] <= box[1] - pad and box[2] + pad <= p[1] <= box[3] - pad)


class _Players:
    """The players with their number inside; whoever is outside the frame is not drawn."""

    def __init__(self, ax, s: dict, box, positions, size: float = PLAYER_SIZE, font: float = 9.0, ring: float = 820, edge: float = 1.4):
        self.box, self.me = box, s["me"]
        self.dots = ax.scatter(positions[:, 0], positions[:, 1], s=size, c=np.where(s["own"], OWN, OPP), edgecolors="white", linewidths=edge, zorder=8)
        self.texts = [ax.text(0, 0, n, color="white", fontsize=font, weight="bold", ha="center", va="center", zorder=8.5, clip_on=True) for n in s["numbers"]]
        self.ring = ax.scatter([0], [0], s=ring, facecolors="none", edgecolors=GOLD, linewidths=2.8, zorder=7.5)
        self.move(positions)

    def move(self, positions):
        shown = np.array([np.isfinite(p).all() and _inside(self.box, p, 0.3) for p in positions])
        self.dots.set_offsets(np.where(shown[:, None], positions, np.nan))
        for text, p, visible in zip(self.texts, positions, shown):
            text.set_visible(bool(visible))
            if visible:
                text.set_position((p[0], p[1]))
        self.ring.set_offsets([positions[self.me]])


class _Ball:
    """The ball (white with a black edge); outside the frame, an arrow at the border with the distance to the player."""

    def __init__(self, ax, box):
        self.box = box
        self.dot = ax.scatter([0], [0], s=120, c="white", edgecolors="black", linewidths=2.2, zorder=12)
        self.arrow = ax.annotate("", xy=(0, 0), xytext=(0, 0), arrowprops={"arrowstyle": "-|>", "lw": 2.4, "color": "black"}, zorder=12)
        self.text = ax.text(0, 0, "", fontsize=_fs(9), weight="bold", ha="center", va="center", zorder=12, bbox={"fc": "white", "ec": "black", "alpha": 0.95})

    def move(self, ball, player, avoid=()):
        if not np.isfinite(ball).all():
            return
        visible = _inside(self.box, ball, 0.5)
        self.dot.set_visible(visible)
        self.arrow.set_visible(not visible)
        self.text.set_visible(not visible)
        if visible:
            self.dot.set_offsets([ball])
            return
        x0, x1, y0, y1 = self.box
        centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        d = ball - centre
        scale = min((x1 - x0 - 8) / 2 / max(abs(d[0]), 1e-9), (y1 - y0 - 6) / 2 / max(abs(d[1]), 1e-9))
        tip = centre + d * scale
        tail = tip - 3.5 * d / np.hypot(*d)
        self.arrow.xy = tuple(tip)
        self.arrow.set_position(tuple(tail))
        self.text.set_position(tuple(tail - 2.6 * d / np.hypot(*d)))
        self.text.set_text(f"ball {np.hypot(*(ball - player)):.0f} m away")
        ax = self.dot.axes
        metres = ax.get_window_extent().width / (x1 - x0)  # pixels per metre
        scale_dpi = ax.figure.dpi / 100.0
        size = (LABEL_PX[0] * TEXT_SCALE * scale_dpi / metres, LABEL_PX[1] * TEXT_SCALE * scale_dpi / metres)
        self.text.set_position(_label_spot(self.text.get_position(), size, np.vstack([np.atleast_2d(player), np.reshape(avoid, (-1, 2))]), self.box))


class _Minimap:
    """The whole pitch with the zoomed window marked, every player and the ball."""

    def __init__(self, fig, s: dict, box, positions, ball, libs):
        ax = fig.add_axes(MINI_BOX)
        hl, hw = s["length"] / 2, s["width"] / 2
        ax.add_patch(libs.Rectangle((-hl, -hw), s["length"], s["width"], facecolor=GRASS, edgecolor="none", zorder=-1))
        draw_pitch(ax, s["length"], s["width"])
        x0, x1, y0, y1 = max(box[0], -hl), min(box[1], hl), max(box[2], -hw), min(box[3], hw)
        ax.add_patch(libs.Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=GOLD, alpha=0.20, edgecolor="none", zorder=1))
        ax.add_patch(libs.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#8a6400", linewidth=2.0, zorder=5))
        self.players = _Players(ax, s, (-hl - 1, hl + 1, -hw - 1, hw + 1), positions, size=125, font=6.4, ring=300, edge=0.7)
        self.halo = ax.scatter([0], [0], s=230, facecolors="none", edgecolors="black", linewidths=1.6, zorder=12)
        self.ball = ax.scatter([0], [0], s=62, c="white", edgecolors="black", linewidths=2.0, zorder=12.5)
        self.axes = ax
        self.move(positions, ball)
        ax.set_xlim(-hl - 1.5, hl + 1.5)
        ax.set_ylim(-hw - 8.5, hw + 4.0)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.text(-hl, -hw - 5, "our goal", fontsize=_fs(9), ha="left", va="center", color=OWN)
        ax.text(0, -hw - 5, "◦ ball", fontsize=_fs(9), ha="center", va="center", color="black")
        ax.text(hl, -hw - 5, "we attack →", fontsize=_fs(9), ha="right", va="center", color=OWN, weight="bold")

    def move(self, positions, ball):
        self.players.move(positions)
        if np.isfinite(ball).all():
            self.halo.set_offsets([ball])
            self.ball.set_offsets([ball])


def _coloured_path(ax, ghost: dict, width: float, libs, upto: int | None = None, alpha: float = 1.0):
    pos, vel = ghost["pos"], ghost["vel"]
    upto = len(pos) - 1 if upto is None else upto
    segments = np.stack([pos[:upto], pos[1 : upto + 1]], axis=1)
    under = libs.LineCollection(segments, colors="white", linewidths=width + 2.4, zorder=5, capstyle="round", alpha=alpha)
    line = libs.LineCollection(segments, cmap=SPEED_MAP, norm=libs.Normalize(0.0, SPEED_MAX_KMH), linewidths=width, zorder=6, capstyle="round", alpha=alpha)
    line.set_array(np.hypot(vel[:upto, 0], vel[:upto, 1]) * 3.6)
    ax.add_collection(under)
    ax.add_collection(line)
    return under, line


def _arrow_head(ax, ghost: dict, libs, alpha: float = 1.0):
    colour = libs.cmap(libs.Normalize(0.0, SPEED_MAX_KMH)(np.hypot(*ghost["vel"][-1]) * 3.6))
    return ax.annotate("", xy=ghost["pos"][-1], xytext=ghost["pos"][-4], zorder=7, arrowprops={"arrowstyle": "-|>", "lw": 1.5, "color": colour, "mutation_scale": 22, "alpha": alpha})


def _ghost_style(s: dict, name: str) -> dict:  # the highlighted one in full, the other faded
    main = _highlight(s) == name
    return {"alpha": 0.8 if main else 0.45, "width": 6.0 if main else WIDTHS[name], "curve_alpha": 1.0 if main else 0.5, "size": PLAYER_SIZE * (1.15 if main else 1.0)}


def _ghost_dot(ax, s: dict, name: str, position, flagged: bool):
    style = _ghost_style(s, name)
    dot = ax.scatter(*position, s=style["size"], c=GOLD, alpha=style["alpha"], edgecolors=BAD if flagged else "black", linewidths=2.6 if flagged else 1.4, zorder=9.5 if style["alpha"] > 0.5 else 9)
    text = ax.text(*position, s["number"], fontsize=9, weight="bold", ha="center", va="center", zorder=10, clip_on=True)
    return dot, text


def _faded_chaser(ax, position):
    return ax.scatter(*position, s=PLAYER_SIZE, c=OPP, alpha=FADED_ALPHA, edgecolors="white", linewidths=1.2, zorder=7.2)


def _legend(fig, s: dict, libs):
    ax = fig.add_axes(LEGEND_BOX)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ghosts, main = s["ghosts"], _highlight(s)
    flagged = _real_line(s) is not None
    rows = 1 + sum(k in ghosts for k in ("pause", "run")) + ("chaser" in ghosts) + (2 if flagged else 0)
    y, step = 0.945, 0.128 if rows <= 5 else 0.105

    def row(label):
        nonlocal y
        ax.text(0.20, y, label, fontsize=_fs(10.5), va="center")
        y -= step

    ax.plot([0.02, 0.15], [y, y], color="0.1", lw=2.4, ls=(0, (1.5, 1.5)))
    ax.scatter([0.15], [y], marker="X", s=80, color="0.1", edgecolors="white", zorder=3)
    row("what the player did (real)")
    if "pause" in ghosts:
        ax.plot([0.02, 0.14], [y, y], color=libs.cmap(0.12), lw=WIDTHS["pause"], solid_capstyle="round")
        if main == "pause":
            ax.scatter([0.15], [y], s=150, c=GOLD, edgecolors="black", zorder=3)
        row("best place to rest")
    if "run" in ghosts:
        ax.annotate("", xy=(0.165, y), xytext=(0.02, y), arrowprops={"arrowstyle": "-|>", "lw": WIDTHS["run"], "color": libs.cmap(0.62)})
        if main == "run":
            ax.scatter([0.095], [y], s=150, c=GOLD, edgecolors="black", zorder=3)
        row("best run")
    if "chaser" in ghosts:
        ax.scatter([0.09], [y], s=150, c=OPP, alpha=FADED_ALPHA, edgecolors="white", zorder=3)
        row("marker chasing the ghost (model)")
    if flagged:
        ax.plot([0.02, 0.165], [y, y], color=BAD, lw=2.2, ls=(0, (1.2, 1.6)))
        row("real line 3 s later")
        ax.scatter([0.09], [y], s=150, c=GOLD, alpha=0.8, edgecolors=BAD, linewidths=2.6, zorder=3)
        row("suggestion offside" if s["attacking"] else "suggestion behind the teammates' line")
    ax.text(0.02, NOTE_Y[0], BIAS_NOTE[0], fontsize=_fs(9.5), va="center", color=GREY)
    ax.text(0.02, NOTE_Y[1], BIAS_NOTE[1], fontsize=_fs(9.5), va="center", color=GREY)
    ax.text(0.02, SPEED_LABEL_Y, "speed of the suggestion (km/h)", fontsize=_fs(9.5), va="center", color=GREY)
    cax = fig.add_axes(SPEED_BOX)
    bar = fig.colorbar(libs.mpl.cm.ScalarMappable(norm=libs.Normalize(0.0, SPEED_MAX_KMH), cmap=SPEED_MAP), cax=cax, orientation="horizontal", ticks=[0, 5, 10, 15, 20, 25, 30])
    bar.ax.tick_params(labelsize=_fs(9))


# --- the figure --------------------------------------------------------------------------------------------------------


def _layout(s: dict, libs, dpi: int):
    fig = libs.Figure(figsize=FIG_SIZE, dpi=dpi)
    libs.Agg(fig)
    ax = fig.add_axes(PITCH_BOX)
    box = _window(s)
    ax.add_patch(libs.Rectangle((-s["length"] / 2, -s["width"] / 2), s["length"], s["width"], facecolor=GRASS, edgecolor="none", zorder=-2))
    draw_pitch(ax, s["length"], s["width"])
    ax.set_xlim(box[0], box[1])
    ax.set_ylim(box[2], box[3])
    ax.set_aspect("equal")
    ax.axis("off")
    role = "attacks →" if s["attacking"] else "defends · attacks →"
    fig.text(PITCH_BOX[0] + PITCH_BOX[2] * 0.68, 0.977, f"{s['own_name']} (blue) {role}", ha="center", va="center", fontsize=_fs(12.5), color=OWN, weight="bold")
    clock_ax = fig.add_axes(CLOCK_BOX)
    clock_ax.axis("off")
    clock_ax.add_patch(libs.Rectangle((0.0, 0.0), 1.0, 1.0, transform=clock_ax.transAxes, facecolor=CARD, edgecolor="0.6"))
    clock = clock_ax.text(0.5, 0.5, "", ha="center", va="center", fontsize=_fs(12), weight="bold", transform=clock_ax.transAxes)
    _panel(fig.add_axes(PANEL_BOX), s, libs)
    _legend(fig, s, libs)
    mini = _Minimap(fig, s, box, s["real"][s["lead"]], s["ball"][s["lead"]], libs)
    return fig, ax, box, clock, mini


def _draw_line(ax, s: dict, box) -> list:
    """The real line 3 s later, if the verdict is INCONCLUSIVE; the line must fit in the zoomed window."""
    x = _real_line(s)
    if x is None or not box[0] + 0.5 < x < box[1] - 0.5:
        return []
    line, = ax.plot([x, x], [-s["width"] / 2, s["width"] / 2], color=BAD, lw=2.2, ls=(0, (1.2, 1.6)), zorder=2.5)
    text = ax.text(x + 0.35, max(box[2], -s["width"] / 2) + 0.6, "real line 3 s later", rotation=90, fontsize=_fs(9), va="bottom", ha="left", color=BAD, zorder=2.5, clip_on=True)
    return [line, text]


def _flag(s: dict, name: str) -> bool:
    return name == "pause" and _real_line(s) is not None


def plot_rest_clip(rest, frames: pd.DataFrame, path=None, ghosts: dict | None = None, names: dict | None = None, numbers: dict | None = None, teams: dict | None = None, pitch: tuple | None = None):
    """Draw one rest as a still image (the moment of the verdict, or of the best run) and return the matplotlib ``Figure``.

    Parameters
    ----------
    rest
        One row of ``select_clips`` (or any rest with ``player_id``, ``period``, ``class`` and a frame: ``clip_frame``, ``peak_frame``
        or ``rest_start``). ``category`` and ``clip_frame`` are filled in when missing.
    frames
        The match tracking table (columns ``frame``, ``period``, ``player_id``, ``team`` as ``home`` / ``away``, ``x``, ``y``,
        ``ball_x``, ``ball_y``; home attacks towards +x), for instance from ``from_kloppy``.
    path
        If given, the PNG is saved there.
    ghosts
        Optional model suggestions, each an array of shape (31, 2) in the player team's view (it attacks towards +x), one point every
        0.1 s from the clip frame to 3 s later: ``pause`` (best place to rest), ``run`` (best run), ``chaser`` (the opponent that
        chases the ghost). Only what is given is drawn.
    names, numbers
        Optional mappings ``player_id -> name`` and ``player_id -> shirt number``; ``teams`` maps ``home`` / ``away`` to a team name.
    pitch
        ``(length, width)`` in metres; the study's 104 x 68 by default.
    """
    libs = _libs()
    s = _scene(rest, frames, ghosts, names, numbers, teams, pitch)
    fig, ax, box, clock, _ = _layout(s, libs, PNG_DPI)
    clock.set_text("best moment to set off" if s["row"]["category"] == "run_opportunity" else "moment of the verdict")
    main = _highlight(s)
    for name, ghost in ((k, s["ghosts"][k]) for k in ("pause", "run") if k in s["ghosts"]):
        style = _ghost_style(s, name)
        _coloured_path(ax, ghost, style["width"] if name == main else WIDTHS[name], libs, alpha=style["curve_alpha"])
        if name == "run":
            _arrow_head(ax, ghost, libs, alpha=style["curve_alpha"])
    mine = s["real"][s["lead"]:, s["me"]]
    ax.plot(mine[:, 0], mine[:, 1], color="0.1", lw=2.4, ls=(0, (1.5, 1.5)), zorder=6.5)
    ax.scatter(*mine[-1], marker="X", s=130, color="0.1", edgecolors="white", zorder=7)
    for name in (k for k in ("pause", "run") if k in s["ghosts"]):
        _ghost_dot(ax, s, name, s["ghosts"][name]["pos"][-1], _flag(s, name))
    if "chaser" in s["ghosts"]:
        _faded_chaser(ax, s["ghosts"]["chaser"]["pos"][-1])
    _draw_line(ax, s, box)
    positions = s["real"][s["lead"]]
    _Players(ax, s, box, positions)
    ends = [g["pos"][-1:] for g in s["ghosts"].values()]
    _Ball(ax, box).move(s["ball"][s["lead"]], positions[s["me"]], avoid=np.vstack([mine, positions, *ends]))
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=PNG_DPI)
    return fig


# --- the GIF -----------------------------------------------------------------------------------------------------------


def _gif_palette(frames: list, libs):
    """One 256-colour palette for the whole animation: the colours that must not degrade are reserved, the rest comes from the frames."""

    def rgb(colour) -> tuple:
        return tuple(int(round(255 * v)) for v in libs.to_rgb(colour))

    def over(colour, alpha: float, ground) -> tuple:
        return rgb(alpha * np.array(libs.to_rgb(colour)) + (1 - alpha) * np.array(libs.to_rgb(ground)))

    fixed = [rgb(x) for x in (OWN, OPP, GOLD, GOOD, BAD, AMBER, GREY, CARD, CARD_EDGE, WARN_FACE, WARN_EDGE, GRASS, "#8a6400")]
    fixed += [over(OPP, FADED_ALPHA, GRASS), over(OPP, FADED_ALPHA, "white")]
    fixed += [rgb(str(g)) for g in np.linspace(0.0, 1.0, 18)]
    fixed += [rgb(libs.cmap(v)[:3]) for v in np.linspace(0.0, 1.0, 72)]
    fixed = list(dict.fromkeys(fixed))
    sample = libs.Image.fromarray(np.concatenate([frames[0], frames[len(frames) // 2], frames[-1]], axis=0))
    rest = sample.quantize(colors=256 - len(fixed), method=libs.Image.Quantize.MEDIANCUT, dither=libs.Image.Dither.NONE).getpalette()[: 3 * (256 - len(fixed))]
    reserved = np.array(fixed)
    extra = [tuple(x) for x in np.array(rest).reshape(-1, 3) if np.abs(reserved - x).max(axis=1).min() > 4]
    colours = (fixed + extra)[:256]
    colours += [colours[0]] * (256 - len(colours))
    palette = libs.Image.new("P", (1, 1))
    palette.putpalette([int(v) for colour in colours for v in colour])
    return palette


def _save_gif(frames: list, path, libs, milliseconds: int = 100):
    palette = _gif_palette(frames, libs)
    images = [libs.Image.fromarray(f).quantize(palette=palette, dither=libs.Image.Dither.NONE) for f in frames]
    images[0].save(path, save_all=True, append_images=images[1:], duration=milliseconds, loop=0, optimize=False, disposal=1)


def gif_static_differences(path) -> dict:
    """Pixels that change, over the whole GIF, in the zones that must stay still (speed bar, legend, panel); all must be 0."""
    libs = _libs()
    image = libs.Image.open(path)
    frames = []
    for k in range(image.n_frames):
        image.seek(k)
        frames.append(np.asarray(image.convert("RGB")).copy())
    height, width = frames[0].shape[:2]

    def region(box):
        x, y, w, h = box
        return slice(int(np.ceil((1 - y - h) * height)), int((1 - y) * height)), slice(int(np.ceil(x * width)), int((x + w) * width))

    x, y, w, h = SPEED_BOX
    zones = {"speed_bar": (x, y - 0.03, w, h + 0.03), "legend": LEGEND_BOX, "panel": PANEL_BOX}
    return {"frames": len(frames), "size": f"{width}x{height}", **{name: int(sum((f[region(b)] != frames[0][region(b)]).any(axis=-1).sum() for f in frames)) for name, b in zones.items()}}


def animate_rest_clip(rest, frames: pd.DataFrame, path, ghosts: dict | None = None, names: dict | None = None, numbers: dict | None = None, teams: dict | None = None, pitch: tuple | None = None) -> Path:
    """Animate one rest as a GIF (1.5 s of real play, the 3 s that follow with the ghosts growing step by step, 1.5 s of pause).

    Same inputs as ``plot_rest_clip``. The GIF has a single palette, so nothing flickers in the legend, panel or speed bar
    (``gif_static_differences`` measures it). Returns the path written.
    """
    libs = _libs()
    s = _scene(rest, frames, ghosts, names, numbers, teams, pitch)
    real, ball_real, me, lead = s["real"], s["ball"], s["me"], s["lead"]
    fig, ax, box, clock, mini = _layout(s, libs, GIF_DPI)
    main = _highlight(s)
    shown = [k for k in ("pause", "run") if k in s["ghosts"]]
    players, ball = _Players(ax, s, box, real[0]), _Ball(ax, box)
    mine, = ax.plot([], [], color="0.1", lw=2.4, ls=(0, (1.5, 1.5)), zorder=6.5)
    late = _draw_line(ax, s, box)
    dots = {name: _ghost_dot(ax, s, name, s["ghosts"][name]["pos"][0], _flag(s, name)) for name in shown}
    chaser = _faded_chaser(ax, s["ghosts"]["chaser"]["pos"][0]) if "chaser" in s["ghosts"] else None
    mini_dot = mini.axes.scatter(*s["ghosts"][main]["pos"][0], s=95, c=GOLD, edgecolors="black", linewidths=1.0, zorder=11) if main is not None else None
    trail: list = []
    total = len(real)
    images = []
    for t in [*range(total), *([total - 1] * END_HOLD)]:
        step = t - lead
        players.move(real[t])
        mini.move(real[t], ball_real[t])
        history = real[max(0, t - 40) : t + 1, me]
        ball.move(ball_real[t], real[t, me], avoid=np.vstack([history, real[t]]))
        mine.set_data(history[:, 0], history[:, 1])
        for artist in trail:
            artist.remove()
        trail.clear()
        for artist in late:
            artist.set_visible(t >= total - 1)
        for artist in (*[a for pair in dots.values() for a in pair], *([chaser] if chaser is not None else []), *([mini_dot] if mini_dot is not None else [])):
            artist.set_visible(step >= 0)
        if step >= 0:
            step = min(step, STEPS)
            for name in shown:
                ghost = s["ghosts"][name]
                if step > 0:
                    style = _ghost_style(s, name)
                    trail.extend(_coloured_path(ax, ghost, style["width"] if name == main else WIDTHS[name], libs, upto=step, alpha=style["curve_alpha"]))
                dots[name][0].set_offsets([ghost["pos"][step]])
                dots[name][1].set_position(tuple(ghost["pos"][step]))
            if chaser is not None:
                chaser.set_offsets([s["ghosts"]["chaser"]["pos"][step]])
            if mini_dot is not None:
                mini_dot.set_offsets([s["ghosts"][main]["pos"][step]])
            clock.set_text(f"+{_num(step * STEP_S, 1)} s · gold: suggestion" if main is not None else f"+{_num(step * STEP_S, 1)} s · real play")
        else:
            clock.set_text(f"−{_num(-step * STEP_S, 1)} s · real play")
        fig.canvas.draw()
        images.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _save_gif(images, path, libs)
    return path

