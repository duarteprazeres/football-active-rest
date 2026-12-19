"""Per-player summary of the classified rests, split between attack and defence.

It reuses the vocabulary and the eligibility thresholds of the player profile (``profile.py``, ``defaults.json``): a rest is
``well_positioned`` or ``reposition`` (the model found a better place to rest), the attacking moments are ``off_org`` and
``off_trans`` and the defending ones ``def_org`` and ``def_trans``. A player with fewer than ``min_games`` matches or
``min_classified`` classified rests on one side is flagged as a short sample (the study uses 3 matches and 60 rests).

The defensive reading is spatial and indicative: the model suggests where the space was, not a firm recommendation to
the coach. The note is a column of the table and the attribute ``table.attrs["defence_note"]``.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from football_active_rest.defaults import load_defaults
from football_active_rest.profile import ATTACK_MOMENTS, CLS_GOOD, CLS_REP, DEFENCE_MOMENTS

__all__ = ["DEFENCE_NOTE", "SUMMARY_COLUMNS", "player_summary"]

#: Explicit note that goes with every defensive row.
DEFENCE_NOTE = "Defensive reading is spatial and indicative: where the model sees space, not a firm recommendation to the coach."
SIDES = ("attack", "defence")
_GOOD_LABELS = {CLS_GOOD}
_REPOSITION_LABELS = {CLS_REP}
SUMMARY_COLUMNS = (
    "player_id", "name", "team", "side", "n_rests", "n_classified", "minutes", "pct_well_positioned", "pct_reposition",
    "median_excess", "run_opportunities", "pct_detected", "n_inconclusive", "short_sample", "note",
)  # fmt: skip


def side_of(rests: pd.DataFrame) -> pd.Series:
    """The side of each rest: the moment of its peak (the one that classes it), or the moment it started in."""
    moment = rests["peak_moment"] if "peak_moment" in rests else pd.Series(np.nan, index=rests.index, dtype=object)
    if "moment_onset" in rests:
        moment = moment.astype(object).where(moment.notna(), rests["moment_onset"].astype(object))
    moment = moment.astype(object)
    side = pd.Series(pd.NA, index=rests.index, dtype=object)
    side[moment.isin(ATTACK_MOMENTS)] = "attack"
    side[moment.isin(DEFENCE_MOMENTS)] = "defence"
    return side


def class_of(rests: pd.DataFrame) -> pd.Series:
    label = rests["class"].astype(object)
    out = pd.Series(np.nan, index=rests.index, dtype=object)
    out[label.isin(_GOOD_LABELS)] = "well_positioned"
    out[label.isin(_REPOSITION_LABELS)] = "reposition"
    return out


def _run_flag(rests: pd.DataFrame) -> pd.Series | None:
    """True where running would have beaten the best way of resting (reading 2, informative)."""
    for column in ("run_dv", "run_ratio"):
        if column in rests:
            return rests[column].astype(float) > 0
    return None


def _minutes_lookup(minutes) -> tuple[Mapping | None, bool]:
    """(mapping, by_side): minutes per player, or per (player, side) when the index has two levels."""
    if minutes is None:
        return None, False
    if isinstance(minutes, pd.DataFrame):
        if minutes.shape[1] != 1:
            raise ValueError("minutes must be a Series or a one-column DataFrame")
        minutes = minutes.iloc[:, 0]
    series = pd.Series(minutes, dtype=float)
    return series.to_dict(), isinstance(series.index, pd.MultiIndex)


def player_summary(rests: pd.DataFrame, minutes=None, names=None, min_games: int | None = None, min_classified: int | None = None) -> pd.DataFrame:
    """One row per player and side (attack, defence) from the table of classified rests.

    Parameters
    ----------
    rests
        One row per rest, as written by the pipeline: ``player_id``, ``class`` (``well_positioned`` / ``reposition``),
        ``peak_moment`` (or ``moment_onset``), ``excess``, ``frac_detected``.
        Optional: ``match_id``, ``team``, ``inconclusive``, ``run_dv`` or ``run_ratio``.
    minutes
        Minutes played, per player (Series indexed by ``player_id``) or per player and side (index ``(player_id, side)``
        with ``side`` in ``attack`` / ``defence``). Without it the column is empty.
    names
        Optional mapping ``player_id -> name``.
    min_games, min_classified
        Short-sample thresholds (default: the study's 3 matches and 60 classified rests, per row of the table; the games
        criterion is skipped when ``match_id`` is missing).

    Columns
    -------
    ``n_rests`` all rests; ``n_classified`` those with a verdict (the denominator of the percentages);
    ``pct_well_positioned`` and ``pct_reposition`` (of the classified); ``median_excess`` the median excess among the rests
    that were classed ``reposition`` (how much the model thought was missed; empty without any);
    ``run_opportunities`` rests in which running would have beaten the best way of resting;
    ``pct_detected`` the mean share of the rest seen by the camera (not extrapolated); ``n_inconclusive`` rests whose verdict is
    not firm (the suggested place ended behind the real line); ``short_sample``; ``note`` (the defensive note on defence rows).
    """
    need = {"player_id", "class"}
    missing = need - set(rests.columns)
    if missing:
        raise ValueError(f"rests lacks the column(s) {sorted(missing)}")
    if "peak_moment" not in rests and "moment_onset" not in rests:
        raise ValueError("rests needs 'peak_moment' (or 'moment_onset') to split attack and defence")
    settings = load_defaults()["player_summary"]
    min_games = settings["min_games"] if min_games is None else min_games
    min_classified = settings["min_classified"] if min_classified is None else min_classified
    lookup, by_side = _minutes_lookup(minutes)
    names = {} if names is None else dict(names)

    t = rests.copy()
    t["_side"], t["_class"] = side_of(t), class_of(t)
    run = _run_flag(t)
    t["_run"] = pd.NA if run is None else run
    t = t[t["_side"].notna()]
    rows = []
    for (player, side), g in t.groupby(["player_id", "_side"], sort=True):
        classified = g["_class"].notna()
        n_cls = int(classified.sum())
        n_rep = int((g["_class"] == "reposition").sum())
        n_good = int((g["_class"] == "well_positioned").sum())
        excess = g.loc[g["_class"] == "reposition", "excess"].astype(float) if "excess" in g else pd.Series(dtype=float)
        games = int(g["match_id"].nunique()) if "match_id" in g else None
        short = n_cls < min_classified or (games is not None and games < min_games)
        if lookup is None:
            minutes_row = np.nan
        else:
            minutes_row = lookup.get((player, side) if by_side else player, np.nan)
        team = g["team"].dropna().astype(str).mode() if "team" in g else pd.Series(dtype=str)
        rows.append({
            "player_id": player,
            "name": names.get(player, ""),
            "team": team.iloc[0] if len(team) else "",
            "side": side,
            "n_rests": len(g),
            "n_classified": n_cls,
            "minutes": minutes_row,
            "pct_well_positioned": 100.0 * n_good / n_cls if n_cls else np.nan,
            "pct_reposition": 100.0 * n_rep / n_cls if n_cls else np.nan,
            "median_excess": float(excess.median()) if len(excess) else np.nan,
            "run_opportunities": int(g["_run"].fillna(False).astype(bool).sum()) if g["_run"].notna().any() else pd.NA,
            "pct_detected": 100.0 * float(g["frac_detected"].astype(float).mean()) if "frac_detected" in g else np.nan,
            "n_inconclusive": int(g["inconclusive"].fillna(False).astype(bool).sum()) if "inconclusive" in g else pd.NA,
            "short_sample": bool(short),
            "note": DEFENCE_NOTE if side == "defence" else "",
        })  # fmt: skip
    out = pd.DataFrame(rows, columns=list(SUMMARY_COLUMNS))
    for column in ("run_opportunities", "n_inconclusive"):
        out[column] = out[column].astype("Int64")
    out.attrs["defence_note"] = DEFENCE_NOTE
    return out
