"""README figures (style A: the visual identity of the final clips). Everything is drawn in English.

Figure 1 (method): one real rest of the 20 matches (model d34) where there was a better option, drawn with
``plot_rest_clip`` on a 16:9 canvas: real trace, ghost of the best pause vs ghost of the best run, full-pitch mini-map,
plain-language panel and verdict.
Figure 2 (result): share of rests that were "well positioned" by position and game moment (table M3 of Phase 4 on d34,
main version: weighted and standardised), with the 95% interval of the bootstrap over matches. No model is recomputed: the
numbers are read from ``data/processed/phase4_d34/rest_profile.parquet``.

Output: ``docs/figures/``. Nothing is written to ``data/``.
Run: ``PYTHONPATH=src:scripts .venv/bin/python scripts/make_readme_figures.py``
"""
from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from football_active_rest import clips
from football_active_rest.clips import (
    AMBER, CARD, CARD_EDGE, GREY, GRASS, OWN, POSITION_LABELS, REST_KEYS, plot_rest_clip, select_clips,
)  # fmt: skip
from football_active_rest.config import Paths
from football_active_rest.ghosts import prepare_match, rest_ghosts

OUT = Path("docs/figures")
FIG_16_9 = (16.0, 9.0)

# The case of figure 1. Rule used to find it: reposition verdicts at the peak of "attacking organisation" (not INCONCLUSIVE),
# a run that also beats resting, a rest of 4-12 s, frac_detected and mean_conf >= 0.97, excess close to the P75 of the
# "reposition" excesses of that moment (as the rule of the final clips); among the 8 nearest (one per match) this one was
# picked by eye because the pause and the run ghosts separate clearly. ``check_case`` re-verifies the rule's conditions.
CASE = {"match_id": 1927964, "player_id": 13542, "period": 1, "rest_start": 11337}

# --- 16:9 canvas for a README ------------------------------------------------------------------------------------------
# The clips are drawn on 16 x 10 inches. For the README the same blocks are laid out on 16 x 9 and every text is 35% bigger, so that
# it stays legible when the picture is shown ~900 px wide: the pitch and the bottom row lose 10% of their height, the mini-map
# (which only fills ~3.8 in of its width) gives the legend more room, and the side panel keeps its three cards.
LAYOUT_16_9 = {
    "FIG_SIZE": FIG_16_9,
    "PITCH_BOX": (0.008, 0.345, 0.620, 0.605),
    "CLOCK_BOX": (0.008, 0.957, 0.205, 0.038),
    "MINI_BOX": (0.006, 0.006, 0.272, 0.322),
    "LEGEND_BOX": (0.290, 0.006, 0.340, 0.322),
    "SPEED_BOX": (0.305, 0.046, 0.300, 0.020),
    "PANEL_BOX": (0.642, 0.006, 0.352, 0.988),
    "TEXT_SCALE": 1.35,
    "NOTE_Y": (0.435, 0.355),
    "SPEED_LABEL_Y": 0.265,
}


@contextmanager
def canvas_16_9():
    """Temporarily swap the layout constants of ``clips`` for the 16:9 ones (restored on exit, also on error)."""
    saved = {k: getattr(clips, k) for k in (*LAYOUT_16_9, "PITCH_RATIO")}
    try:
        for key, value in LAYOUT_16_9.items():
            setattr(clips, key, value)
        pitch, size = LAYOUT_16_9["PITCH_BOX"], LAYOUT_16_9["FIG_SIZE"]
        clips.PITCH_RATIO = pitch[2] * size[0] / (pitch[3] * size[1])
        yield
    finally:
        for key, value in saved.items():
            setattr(clips, key, value)


# --- figure 1 ----------------------------------------------------------------------------------------------------------


def load_rests(paths: Paths) -> pd.DataFrame:
    """The rests of model d34 with the position group and the end frame (needed to replan the rest)."""
    rests = pd.read_parquet(paths.processed / "d34" / "rests.parquet")
    extra = pd.read_parquet(paths.processed / "phase4_d34" / "rests_features.parquet", columns=[*REST_KEYS, "position_group", "end", "n_frames"])
    return rests.merge(extra, on=REST_KEYS, how="left")


def check_case(rests: pd.DataFrame, case: dict) -> pd.Series:
    """Fail loudly if the chosen rest does not meet the conditions of the rule above."""
    mask = np.ones(len(rests), bool)
    for key, value in case.items():
        mask &= (rests[key] == value).to_numpy()
    found = rests[mask]
    if len(found) != 1:
        raise RuntimeError(f"expected one rest for {case}, found {len(found)}")
    row = found.iloc[0]
    clean = (
        row["class"] == "reposition" and row["peak_moment"] == "off_org" and not row["inconclusive"] and row["run_dv"] > 0
        and 4 <= row["duration"] <= 12 and row["frac_detected"] >= 0.97 and row["mean_conf"] >= 0.97
    )
    if not clean:
        raise RuntimeError(f"the chosen rest does not meet the selection rule: {row.to_dict()}")
    # the same rest must come out of the package's own selector
    picked = select_clips(found, n=1, category="reposition", moment="off_org")
    if picked.empty:
        raise RuntimeError("select_clips does not accept the chosen rest")
    return row


def match_labels(paths: Paths, match_id: int) -> tuple[dict, dict, dict, tuple]:
    """Player names and shirt numbers, team names and pitch size of one match (from the raw match file)."""
    meta = json.loads((paths.raw_match(match_id) / f"{match_id}_match.json").read_text())
    names = {int(p["id"]): p["short_name"].strip() for p in meta["players"]}
    numbers = {int(p["id"]): str(p["number"]) for p in meta["players"]}
    teams = {"home": meta["home_team"]["name"], "away": meta["away_team"]["name"]}
    return names, numbers, teams, (float(meta["pitch_length"]), float(meta["pitch_width"]))


def figure_method(paths: Paths, out: Path) -> dict:
    rests = load_rests(paths)
    row = check_case(rests, CASE)
    names, numbers, teams, pitch = match_labels(paths, CASE["match_id"])
    frames = pd.read_parquet(paths.processed / "frames.parquet", filters=[("match_id", "=", CASE["match_id"])])
    model = prepare_match(frames, pitch)
    result = rest_ghosts(frames, row.to_dict(), model=model)
    rest, ghosts = result["rest"], result["ghosts"]
    if not {"pause", "run"} <= set(ghosts):
        raise RuntimeError(f"the case must show both ghosts, got {sorted(ghosts)}")
    with canvas_16_9():
        fig = plot_rest_clip(rest, frames, out, ghosts=ghosts, names=names, numbers=numbers, teams=teams, pitch=pitch)
    return {
        "match_id": CASE["match_id"], "player": names[CASE["player_id"]], "player_id": CASE["player_id"], "number": numbers[CASE["player_id"]],
        "period": CASE["period"], "frame": int(rest["clip_frame"]), "excess": float(rest["excess"]), "class": rest["class"], "ghosts": sorted(ghosts),
    }


# --- figure 2 ----------------------------------------------------------------------------------------------------------

POSITIONS = ["centre_back", "full_back", "defensive_midfielder", "central_midfielder", "winger", "centre_forward"]
MOMENT_ORDER = ["off_org", "def_org", "off_trans", "def_trans"]
# Phase-4 policy that carries the main (all-verdicts) numbers of each moment; the defensive ones also exist without INCONCLUSIVE.
POLICY = {"off_org": "all", "def_org": "with INCONCLUSIVE", "off_trans": "all", "def_trans": "with INCONCLUSIVE"}
TITLES = {
    "off_org": "Attacking organisation\n(with ball)", "def_org": "Defensive organisation\n(without ball)",
    "off_trans": "Attacking\ntransition", "def_trans": "Defensive\ntransition",
}  # fmt: skip


def read_m3(paths: Paths) -> pd.DataFrame:
    """Table M3 (main version) of Phase 4 with its interval, plus the same table without INCONCLUSIVE rests for the defence."""
    table = pd.read_parquet(paths.processed / "phase4_d34" / "rest_profile.parquet")
    table = table[(table["measure"] == "M3") & (table["version"] == "main")]
    main = pd.concat([table[(table["moment"] == m) & (table["policy"] == p)] for m, p in POLICY.items()])
    without = table[(table["policy"] == "without INCONCLUSIVE")][["moment", "position_group", "est"]].rename(columns={"est": "est_without"})
    main = main.merge(without, on=["moment", "position_group"], how="left")
    if len(main) != len(MOMENT_ORDER) * len(POSITIONS):
        raise RuntimeError(f"expected {len(MOMENT_ORDER) * len(POSITIONS)} cells, got {len(main)}")
    return main


def _badge(fig, text: str, x: float, y: float, colour: str, size: float = 12.5):
    """A rounded seal with white bold text, like the INCONCLUSIVE seal of the clips (figure coordinates)."""
    fig.text(x, y, text, color="white", weight="bold", fontsize=size, ha="center", va="center", bbox={"boxstyle": "round,pad=0.4,rounding_size=0.5", "fc": colour, "ec": colour})


def figure_result(paths: Paths, out: Path) -> dict:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import FancyBboxPatch

    data = read_m3(paths)
    fig = Figure(figsize=FIG_16_9, dpi=100)
    FigureCanvasAgg(fig)
    fig.patch.set_facecolor("white")
    fig.text(0.02, 0.953, "How often was a resting player already well positioned?", fontsize=26, weight="bold", ha="left", va="center")
    fig.text(0.02, 0.900, "Share of rests with no clearly better place to rest, by position and game moment · 20 A-League matches, 2024/25", fontsize=15, color=GREY, ha="left", va="center")
    left, width, gap, bottom, top = 0.215, 0.172, 0.020, 0.215, 0.725
    labels = [POSITION_LABELS[p] for p in POSITIONS]
    y = np.arange(len(POSITIONS))[::-1]  # first position at the top
    for k, moment in enumerate(MOMENT_ORDER):
        ax = fig.add_axes((left + k * (width + gap), bottom, width, top - bottom))
        ax.set_facecolor(GRASS)
        block = data[data["moment"] == moment].set_index("position_group").loc[POSITIONS]
        ax.set_xlim(-4, 112)  # room on the right so that the value above a dot at 100% stays inside the panel
        ax.set_ylim(-0.7, len(POSITIONS) - 0.3)
        ax.set_xticks([0, 50, 100])
        ax.set_xticklabels(["0", "50", "100"], fontsize=13, color=GREY)
        ax.grid(axis="x", color="white", lw=1.4)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("0.6")
        ax.tick_params(axis="x", length=0, pad=4)
        ax.set_yticks(y)
        ax.set_yticklabels(labels if k == 0 else [], fontsize=15)
        ax.tick_params(axis="y", length=0)
        est, lo, hi = block["est"].to_numpy() * 100, block["lo"].to_numpy() * 100, block["hi"].to_numpy() * 100
        ax.hlines(y, lo, hi, color=OWN, lw=5.0, alpha=0.45, zorder=3, capstyle="round")
        ax.scatter(est, y, s=190, color=OWN, edgecolors="white", linewidths=1.8, zorder=4)
        for yi, e in zip(y, est):  # every value sits above its dot, centred on it
            ax.text(e, yi + 0.40, f"{e:.0f}%", fontsize=15, weight="bold", color=OWN, ha="center", va="center", zorder=5)
        centre = left + k * (width + gap) + width / 2
        fig.text(centre, 0.775, TITLES[moment], fontsize=15, weight="bold", ha="center", va="center")
        if moment.startswith("def"):
            _badge(fig, "INDICATIVE", centre, 0.845, AMBER)
        n = block["n_classified"]
        fig.text(centre, 0.158, f"{'few rests: ' if moment.endswith('trans') else ''}{int(n.min()):,}–{int(n.max()):,} per position", fontsize=12.5, color=GREY, ha="center", va="center")
    fig.text(left + 0.5 * (4 * width + 3 * gap), 0.118, "x axis in % · dot = share well positioned · bar = 95% interval (resampling whole matches)", fontsize=13, color=GREY, ha="center", va="center")
    # the defensive note and the sensitivity to the INCONCLUSIVE rests, as in the cards of the clips
    diff = (data["est"] - data["est_without"]).abs().dropna().max() * 100
    box = fig.add_axes((0.02, 0.014, 0.96, 0.072))
    box.axis("off")
    box.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.12", mutation_aspect=0.072 * 9 / (0.96 * 16) * 4, facecolor=CARD, edgecolor=CARD_EDGE, linewidth=1.2, transform=box.transAxes))
    box.text(0.012, 0.72, "Defensive reading is spatial / indicative: a reading by the model, not a firm recommendation to the coach.", fontsize=13.5, weight="bold", color="0.15", ha="left", va="center", transform=box.transAxes)
    box.text(0.012, 0.27, f"Defensive panels include rests with an INCONCLUSIVE verdict; leaving them out moves any cell by at most about {diff:.1f} points.", fontsize=13, color=GREY, ha="left", va="center", transform=box.transAxes)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100)
    return {"cells": len(data), "max_diff_inconclusive_pp": float(diff), "path": str(out)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", choices=("method", "result"), help="draw only one figure")
    args = parser.parse_args()
    paths = Paths()
    out = paths.root / OUT
    if args.only != "result":
        print("figure 1:", figure_method(paths, out / "fig1_method.png"))
    if args.only != "method":
        print("figure 2:", figure_result(paths, out / "fig2_result.png"))


if __name__ == "__main__":
    main()
