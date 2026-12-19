"""Minimal pitch plots for the notebooks.

NOTE: it lives in the package (and not in the notebook) because of the rule "logic lives in the package".
Matplotlib is a development dependency, so it is imported only inside
the function that uses it: whoever installs the package without matplotlib can still
use everything else.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from football_active_rest.config import DEFAULT_PITCH_LENGTH_M, DEFAULT_PITCH_WIDTH_M, FRAME_RATE_HZ

_COLORS = {"home": "tab:blue", "away": "tab:red"}


# WHAT IT DOES: draws the pitch lines (boundaries, halfway line, centre circle, penalty areas).
# WHY: background of the notebook plots, in the same frame as the data (origin at the centre, metres).
def draw_pitch(ax, length: float = DEFAULT_PITCH_LENGTH_M, width: float = DEFAULT_PITCH_WIDTH_M):
    """Draws the pitch lines with the origin at the centre (same frame as the data)."""
    from matplotlib.patches import Circle, Rectangle

    hl, hw = length / 2, width / 2
    ax.add_patch(Rectangle((-hl, -hw), length, width, fill=False, color="0.3"))
    ax.plot([0, 0], [-hw, hw], color="0.3")
    ax.add_patch(Circle((0, 0), 9.15, fill=False, color="0.3"))
    for sign in (-1, 1):  # penalty areas: 16.5 m deep, 40.32 m wide
        ax.add_patch(Rectangle((sign * hl - (16.5 if sign > 0 else 0), -20.16), 16.5, 40.32, fill=False, color="0.3"))
    ax.set_xlim(-hl - 5, hl + 5)
    ax.set_ylim(-hw - 5, hw + 5)
    ax.set_aspect("equal")
    return ax


# WHAT IT DOES: draws the positions of the 22 players and the ball in a frame, coloured by team.
#            Filled circle = detected by the camera; empty circle = extrapolated position.
# WHY: to see, in the notebook, the "before" and the "after" of the normalisation and confirm the direction visually.
# INPUT: matplotlib axis + rows of a single frame (+ optional title, attack arrows and pitch dimensions).
def plot_frame(
    ax,
    frame: pd.DataFrame,
    title: str = "",
    attack_arrows: dict[str, int] | None = None,
    pitch_length: float = DEFAULT_PITCH_LENGTH_M,
    pitch_width: float = DEFAULT_PITCH_WIDTH_M,
):
    """Draws a frame (rows with the same `frame`). Empty circle = extrapolated (undetected) position.

    `attack_arrows` maps 'home'/'away' to +1/-1 and draws the attack direction of each team
    (this is what lets the notebook show the "before" and the "after" of the normalisation).
    """
    if frame.empty:
        raise ValueError("empty frame")
    draw_pitch(ax, pitch_length, pitch_width)
    for team, g in frame.groupby("team", observed=True):
        # NOTE: an empty `is_detected` (<NA>, coming from from_kloppy) = unknown confidence: drawn as detected
        det = g["is_detected"].fillna(True).astype(bool)
        ax.scatter(g.loc[det, "x"], g.loc[det, "y"], c=_COLORS[team], s=60, label=f"{team}")
        ax.scatter(g.loc[~det, "x"], g.loc[~det, "y"], facecolors="none", edgecolors=_COLORS[team], s=60)
    ax.scatter(frame["ball_x"].iloc[0], frame["ball_y"].iloc[0], c="k", s=25, marker="o", label="ball")
    if attack_arrows:
        for team, sign in attack_arrows.items():
            y_arrow = pitch_width / 2 + 3  # outside the lines, so as not to cover players
            y = y_arrow if team == "home" else -y_arrow
            ax.annotate("", xy=(sign * 25, y), xytext=(0, y), arrowprops={"arrowstyle": "->", "color": _COLORS[team], "lw": 2})
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    return ax


# WHAT IT DOES: heat map of positions (where players spend most time) over the pitch.
# WHY: EDA: to see the "zone of action" of each position and confirm that the roles (CB, LW...) make sense
#           spatially. Each cell counts frames (or % of the total if `normalise=True`).
# INPUT: matplotlib axis + x and y (in metres, normalised frame).
def plot_heatmap(ax, x, y, bins: tuple[int, int] = (26, 17), title: str = "", normalise: bool = True,
                 pitch_length: float = DEFAULT_PITCH_LENGTH_M, pitch_width: float = DEFAULT_PITCH_WIDTH_M):
    draw_pitch(ax, pitch_length, pitch_width)
    h, xe, ye = np.histogram2d(
        x, y, bins=bins, range=[[-pitch_length / 2, pitch_length / 2], [-pitch_width / 2, pitch_width / 2]]
    )
    if normalise:
        h = 100 * h / h.sum()
    mesh = ax.pcolormesh(xe, ye, h.T, cmap="YlOrRd", alpha=0.85, zorder=0)
    ax.set_title(title)
    return mesh


# WHAT IT DOES: draws a correlation matrix as a colour map (blue = negative, red = positive),
#            with the value written in each cell if the matrix is small.
# HOW TO READ: +1 = both variables rise together; -1 = one rises when the other falls; 0 = no (monotone) relationship.
#           Correlation is NOT causation: two numbers can move together because of a common cause.
# INPUT: matplotlib axis + square correlation matrix.
def plot_correlation(ax, corr: pd.DataFrame, title: str = "", annotate: bool | None = None):
    n = len(corr)
    im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(n), labels=corr.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(n), labels=corr.index, fontsize=8)
    if annotate is None:
        annotate = n <= 14
    if annotate:
        for i in range(n):
            for j in range(n):
                v = corr.iat[i, j]
                if pd.notna(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if abs(v) > 0.6 else "black")
    ax.set_title(title)
    return im


# =====================================================================================================================
# Visual examples of a rest (static figure and animated "footage"), in coach language
# =====================================================================================================================

MOMENT_LABELS_PT = {  # display labels (the name is kept; the text is English)
    "off_org": "Offensive Organisation (with ball)",
    "def_org": "Defensive Organisation (without ball)",
    "off_trans": "Offensive Transition",
    "def_trans": "Defensive Transition",
}
POSITION_LABELS_PT = {
    "centre_back": "Centre-Back",
    "full_back": "Full-Back",
    "defensive_midfielder": "Defensive Midfielder",
    "central_midfielder": "Interior / Attacking Midfielder",
    "winger": "Winger",
    "centre_forward": "Striker",
}
# the 30 factors of factors.py, in football vocabulary (the test guarantees they cover exactly FACTORS)
FACTOR_LABELS_PT = {
    "atk_A1_option_value": "Open and valuable passing lane",
    "atk_A2_line_importance": "Unique importance of the passing lane",
    "atk_A3_interference": "Not blocking a teammate's passing lane",
    "atk_A4_redundancy": "Separation from a teammate's lane",
    "atk_B1_open_support": "Oriented support, free of pressure",
    "atk_B2_free_space": "Free space to receive and progress",
    "atk_B3_superiority": "Numerical superiority in the zone",
    "atk_B4_depth": "Depth behind the defence",
    "atk_C1_pinning": "Pinning of opposing defenders",
    "eq_E1_space_cover": "Preventive protection of dangerous space",
    "eq_E2_forward_control": "Watching the opposing forwards",
    "eq_E3_cover_time": "Fast recovery of the base position",
    "def_A1_cover_shadow": "Cover shadow (closes the pass)",
    "def_A2_reach_receiver": "Quick reach to the likely receiver",
    "def_B1_direct_opponent": "Control of the direct opponent",
    "def_B2_cover_presser": "Cover for the pressing teammate",
    "def_B3_block_advance": "Closing the carrier's progression",
    "def_C1_spacing": "Compactness between lines and teammates",
    "def_C2_offside_line": "Alignment with the offside line",
    "def_C3_sector_balance": "Numerical balance of the sector",
    "def_C4_switch_cost": "Readiness to shift if the ball switches",
    "def_D1_transition_threat": "Threat ready for a counter-attack",
    "dtr_T1_contain": "Immediate containment of the carrier",
    "dtr_T2_balance": "Recovery of the balanced position",
    "dtr_T3_vertical": "Closing the vertical pass",
    "dtr_T4_zone_cover": "Covering a critical zone",
    "otr_O1_first_exit": "Clean first-exit option",
    "otr_O2_stretch": "Stretching the opposing defence",
    "otr_O3_pinning": "Pinning defenders in transition",
    "otr_O4_support": "Useful support to the ball carrier",
}
OWN_COLOR, OPP_COLOR, GOOD_COLOR, BAD_COLOR = "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"


# WHAT IT DOES: match clock ("1st Half · 29:04") of a frame, from the `start_frame` of each half in match.json (10 Hz).
# NOTE: after the 45 minutes of the half, it shows the stoppage time: "45:00+02:10" in the 1st and "90:00+01:00" in the 2nd. Before the
#   opening whistle it stays at 00:00. Only the two regular halves are defined.
# INPUT -> OUTPUT: frame, half (1 or 2), `match_periods` list of match.json -> text.
def format_match_clock(frame: int, period: int, match_periods: list[dict]) -> str:
    starts = {int(p["period"]): int(p["start_frame"]) for p in match_periods}
    if period not in (1, 2) or period not in starts:
        raise ValueError(f"unsupported period {period!r}; known periods: {sorted(starts)}")
    elapsed = max(0.0, (frame - starts[period]) / FRAME_RATE_HZ)
    mm, ss = divmod(int(elapsed), 60)
    base_minute = 0 if period == 1 else 45
    if elapsed > 45 * 60:
        em, es = divmod(int(elapsed - 45 * 60), 60)
        return f"{'1st' if period == 1 else '2nd'} Half · {base_minute + 45}:00+{em:02d}:{es:02d}"
    return f"{'1st' if period == 1 else '2nd'} Half · {base_minute + mm:02d}:{ss:02d}"


# WHAT IT DOES: coordinates (x, y) from the perspective of team `team` ('home' or 'away'): the team always attacks from left to right.
# NOTE: the stored tracking has home attacking +x and away -x; for away it rotates 180 degrees (negates x and y).
def team_view(x, y, team: str):
    sign = 1.0 if team == "home" else -1.0
    return sign * np.asarray(x, float), sign * np.asarray(y, float)


# WHAT IT DOES: the player to mark in a frame: (position in the table, label) or None. With the passing-model columns it follows the SAME rule
#   as the rest value (ball.py): "carrier" with the ball controlled, "last to control" with the ball in flight, nobody with the
#   ball loose or with no moment.
def _ball_marker(frame: pd.DataFrame):
    if "carrier_id" in frame.columns:
        state = frame["ball_state"].iloc[0]
        if pd.isna(state) or state == "loose":
            return None
        player = frame["carrier_id" if state == "controlled" else "passer_id"].iloc[0]
        hit = np.flatnonzero(frame["player_id"].to_numpy() == player) if pd.notna(player) else []
        return (int(hit[0]), "carrier" if state == "controlled" else "last to control") if len(hit) else None
    k = _carrier_position(frame)
    return None if k is None else (k, "carrier")


# WHAT IT DOES: fallback for tables without the passing-model columns: the player of the team in possession (`possession_team`) closest to the ball.
def _carrier_position(frame: pd.DataFrame):
    poss = frame["possession_team"].iloc[0] if "possession_team" in frame else None
    if poss is None or pd.isna(poss) or pd.isna(frame["ball_x"].iloc[0]):
        return None
    mine = frame["team"].astype(str).to_numpy() == str(poss)
    if not mine.any():
        return None
    d = np.hypot(frame["x"].to_numpy(float) - frame["ball_x"].iloc[0], frame["y"].to_numpy(float) - frame["ball_y"].iloc[0])
    d = np.where(mine, d, np.inf)
    return int(np.argmin(d))


# WHAT IT DOES: draws the pitch and the 22 players and the ball of ONE frame from the perspective of the analysed player's team, with the player
#   highlighted (ring), the ball carrier marked and, optionally, the trail of each player and of the ball.
# PARAMETERS: `info` (teams, player, pitch dimensions); `ring` = ("rest" | "outside" | None, text) draws the full golden ring
#   (at rest) or dashed grey (decelerating/reacting) with the text beside it; `trails` = {player_id: (xs, ys), "ball": (xs, ys)}
#   already in the team perspective.
def draw_example_frame(ax, frame: pd.DataFrame, info: dict, ring: tuple | None = None, trails: dict | None = None):
    length, width = float(info.get("pitch_length", DEFAULT_PITCH_LENGTH_M)), float(info.get("pitch_width", DEFAULT_PITCH_WIDTH_M))
    draw_pitch(ax, length, width)
    team = info["team"]
    x, y = team_view(frame["x"], frame["y"], team)
    bx, by = team_view(frame["ball_x"].iloc[0], frame["ball_y"].iloc[0], team)
    own = frame["team"].astype(str).to_numpy() == team
    det = frame["is_detected"].fillna(True).astype(bool).to_numpy() if "is_detected" in frame else np.ones(len(frame), bool)
    ids = frame["player_id"].to_numpy()
    if trails:
        for pid, color in zip(ids, np.where(own, OWN_COLOR, OPP_COLOR)):
            if pid in trails and len(trails[pid][0]) > 1:
                ax.plot(*trails[pid], color=color, alpha=0.35, lw=2.0, zorder=2, solid_capstyle="round")
        if "ball" in trails and len(trails["ball"][0]) > 1:
            ax.plot(*trails["ball"], color="k", alpha=0.45, lw=1.6, zorder=2)
    for mask, color, label in ((own, OWN_COLOR, f"{info['own_name']} (player's team)"), (~own, OPP_COLOR, info["opp_name"])):
        ax.scatter(x[mask & det], y[mask & det], c=color, s=70, zorder=3, label=label, edgecolors="white", linewidths=0.8)
        ax.scatter(x[mask & ~det], y[mask & ~det], facecolors="none", edgecolors=color, s=70, zorder=3, linewidths=1.4)
    ax.scatter([bx], [by], c="k", s=34, zorder=4, label="Ball")
    marker = _ball_marker(frame)
    if marker is not None:
        k, text = marker
        ax.scatter([x[k]], [y[k]], s=190, facecolors="none", edgecolors="k", linewidths=1.8, zorder=4)
        ax.annotate(text, (x[k], y[k]), xytext=(0, -17), textcoords="offset points", ha="center", fontsize=8.5, zorder=6)
    me = np.flatnonzero(ids == info["player_id"])
    if len(me):
        px, py = float(x[me[0]]), float(y[me[0]])
        if ring is None or ring[0] == "rest":
            ax.scatter([px], [py], s=520, facecolors="none", edgecolors="#d4a017", linewidths=3.2, zorder=5)
        elif ring[0] == "outside":
            ax.scatter([px], [py], s=520, facecolors="none", edgecolors="0.45", linewidths=2.0, linestyles="--", zorder=5)
        label = f"#{info['player_number']} {info['player_name']}" + (f"\n{ring[1]}" if ring and ring[1] else "")
        ax.annotate(label, (px, py), xytext=(12, 15), textcoords="offset points", fontsize=10, weight="bold", zorder=7,
                    bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "0.6", "alpha": 0.9})  # fmt: skip
    ax.annotate("", xy=(0.62, 1.045), xytext=(0.38, 1.045), xycoords="axes fraction", arrowprops={"arrowstyle": "-|>", "lw": 2, "color": OWN_COLOR})
    ax.text(0.5, 1.075, f"{info['own_name']}: the player's team attacks \u2192", transform=ax.transAxes, ha="center", fontsize=10.5, color=OWN_COLOR, weight="bold")
    ax.legend(loc="lower left", fontsize=8, framealpha=0.9, ncol=3)
    ax.set_xlim(-length / 2 - 3, length / 2 + 3)
    ax.set_ylim(-width / 2 - 3, width / 2 + 3)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax


# WHAT IT DOES: the right-hand panel: readable header (match, minute, player, moment, VR, loss risk) and the 5 largest
#   contributions as horizontal bars (green = helps the team, red = hurts).
# PARAMETERS: `breakdown` (from `factor_breakdown`, or None for the header only) with `factor` and `vr_share` (the part of the VR; failing
#   that, `contribution`);
#   `status` is an optional extra line (for example, "at rest" or "moving"); an omitted `vr`/`p_loss` uses those of `info`,
#   unless `show_value=False` (frames outside the rest, with no value).
def draw_info_panel(ax_head, ax_bar, info: dict, breakdown: pd.DataFrame | None, status: str | None = None, vr: float | None = None, p_loss: float | None = None, show_value: bool = True):
    ax_head.clear()
    ax_bar.clear()
    ax_head.axis("off")
    ax_head.set_xlim(0, 1)
    ax_head.set_ylim(0, 1)
    if show_value:
        vr = info.get("vr") if vr is None else vr
        p_loss = info.get("p_loss") if p_loss is None else p_loss
    else:
        vr = p_loss = None
    pos = POSITION_LABELS_PT.get(info["position_group"], info["position_group"])
    rows = [
        ("Match", f"{info['home_name']} vs {info['away_name']}"),
        ("Minute", info["clock"]),
        ("Player", f"#{info['player_number']} {info['player_name']} ({info['own_name']}) \u2014 {pos} ({info['role']})"),
        ("Moment", MOMENT_LABELS_PT.get(info["moment"], info["moment"])),
    ]
    if info.get("rest_duration_s") is not None:
        rows.append(("Rest", f"{info['rest_duration_s']:.1f} s"))
    if status:
        rows.append(("Status", status))
    y = 0.97
    for label, value in rows:
        ax_head.text(0.0, y, label + ":", fontsize=10, color="0.35", weight="bold", va="top")
        ax_head.text(0.17, y, value, fontsize=10, va="top")
        y -= 0.125
    if vr is not None:
        ax_head.text(0.0, y - 0.01, "Rest value:", fontsize=10.5, color="0.35", weight="bold", va="top")
        ax_head.text(0.30, y - 0.01, f"{vr:+.2f}", fontsize=15, weight="bold", va="top", color=GOOD_COLOR if vr > 0 else BAD_COLOR)
        if p_loss is not None:
            ax_head.text(0.50, y - 0.01, "Loss risk in 5 s:", fontsize=10.5, color="0.35", weight="bold", va="top")
            ax_head.text(0.88, y - 0.01, f"{p_loss * 100:.0f}%", fontsize=13, weight="bold", va="top")
    if breakdown is None or len(breakdown) == 0:
        ax_bar.axis("off")
        return
    column = "vr_share" if "vr_share" in breakdown.columns else "contribution"
    top = breakdown.head(5)
    vals = top[column].to_numpy(float)
    labels = [FACTOR_LABELS_PT.get(f, f) for f in top["factor"]]
    ypos = np.arange(len(vals))[::-1]
    ax_bar.barh(ypos, vals, color=[GOOD_COLOR if v > 0 else BAD_COLOR for v in vals], height=0.62)
    ax_bar.axvline(0, color="k", lw=1)
    lim = max(0.1 if column == "vr_share" else 1.0, float(np.abs(vals).max()) * 1.35)
    ax_bar.set_xlim(-lim, lim)
    ax_bar.set_yticks(ypos)
    ax_bar.set_yticklabels(labels, fontsize=9.5)
    for yy, v in zip(ypos, vals):
        ax_bar.text(v + (0.04 * lim if v >= 0 else -0.04 * lim), yy, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=9.5, weight="bold")
    title = "Largest shares of the rest value (all added together give the value)" if column == "vr_share" else "Largest contributions to the rest value"
    ax_bar.set_title(f"{title}\n(green helps the team, red hurts)", fontsize=9.5, loc="left")
    ax_bar.spines[["top", "right"]].set_visible(False)
    ax_bar.tick_params(axis="x", labelsize=8)


# WHAT IT DOES: static figure of an example: pitch on the left, readable panel on the right.
# INPUT -> OUTPUT: table of ONE frame (22 players), `info` (see `draw_info_panel`) and breakdown -> matplotlib figure.
# Layout common to the static figure and the animation: the pitch on the left, the panel on the right; `wspace` leaves room so the (long)
# bar labels do not invade the pitch, and `top` leaves room for the title and the attack arrow.
FIGURE_SIZE = (17.0, 6.8)
GRID_KWARGS = dict(width_ratios=[1.3, 1], height_ratios=[1, 1.15], hspace=0.28, wspace=0.42, left=0.02, right=0.985, top=0.83, bottom=0.07)


def plot_rest_example(frame: pd.DataFrame, info: dict, breakdown: pd.DataFrame | None, title: str = ""):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=FIGURE_SIZE)
    gs = fig.add_gridspec(2, 2, **GRID_KWARGS)
    ax = fig.add_subplot(gs[:, 0])
    draw_example_frame(ax, frame, info)
    draw_info_panel(fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1]), info, breakdown)
    if title:
        fig.suptitle(title, fontsize=13, weight="bold", x=0.02, y=0.985, ha="left")
    return fig


# WHAT IT DOES: animated 2D "footage" of a play: the sequence of frames with a trail of the last second, match clock, the player
#   highlighted and, during the rest, the value and the bars of the nearest scored frame.
# PARAMETERS: `seq` = contiguous frame table (includes the 10 frames before the first drawn, for the trail); `plot_frames` =
#   frames to draw; `rest_start`/`rest_end` = rest interval; `scored` = {scored frame: {"vr", "p_loss", "breakdown"}}.
# OUTPUT: writes the GIF to `out_path` (PillowWriter) and returns the number of frames drawn.
def animate_rest_example(seq: pd.DataFrame, plot_frames: list[int], info: dict, rest_start: int, rest_end: int, scored: dict, match_periods: list[dict], out_path, fps: int = 5, trail_frames: int = 10, dpi: int = 70) -> int:
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    by_frame = {int(f): g.reset_index(drop=True) for f, g in seq.groupby("frame")}
    team = info["team"]
    pitch_frames = [f for f in plot_frames if f in by_frame]
    scored_frames = np.array(sorted(scored))
    fig = plt.figure(figsize=FIGURE_SIZE)
    gs = fig.add_gridspec(2, 2, **GRID_KWARGS)
    ax = fig.add_subplot(gs[:, 0])
    ax_head, ax_bar = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])

    def trails_at(f):
        out, hist = {}, [by_frame[k] for k in range(f - trail_frames + 1, f + 1) if k in by_frame]
        if len(hist) < 2:
            return out
        for pid in by_frame[f]["player_id"]:
            pts = [(h.loc[h["player_id"] == pid, "x"].iloc[0], h.loc[h["player_id"] == pid, "y"].iloc[0]) for h in hist if (h["player_id"] == pid).any()]
            xs, ys = team_view([p[0] for p in pts], [p[1] for p in pts], team)
            out[pid] = (xs, ys)
        bxs, bys = team_view([h["ball_x"].iloc[0] for h in hist], [h["ball_y"].iloc[0] for h in hist], team)
        out["ball"] = (bxs, bys)
        return out

    def draw(i):
        f = pitch_frames[i]
        frame = by_frame[f]
        me = frame.loc[frame["player_id"] == info["player_id"]]
        kmh = float(me["speed"].iloc[0]) * 3.6 if len(me) and "speed" in me and pd.notna(me["speed"].iloc[0]) else None
        speed_txt = f"{kmh:.1f} km/h" if kmh is not None else ""
        resting = rest_start <= f <= rest_end
        ax.clear()
        draw_example_frame(ax, frame, info, ring=("rest" if resting else "outside", speed_txt), trails=trails_at(f))
        local = dict(info, clock=format_match_clock(f, info["period"], match_periods))
        if resting and len(scored_frames):
            near = int(scored_frames[np.argmin(np.abs(scored_frames - f))])
            s = scored[near]
            draw_info_panel(ax_head, ax_bar, local, s["breakdown"], status="at rest", vr=s["vr"], p_loss=s["p_loss"])
        else:
            draw_info_panel(ax_head, ax_bar, local, None, status="decelerating / reacting (outside the rest)" if f < rest_start else "already moving (outside the rest)", show_value=False)
            ax_bar.axis("off")
            ax_bar.text(0, 0.5, "No value outside the rest period.", fontsize=10, color="0.4", transform=ax_bar.transAxes)

    anim = FuncAnimation(fig, draw, frames=len(pitch_frames), interval=1000 // fps)
    anim.save(str(out_path), writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    return len(pitch_frames)
