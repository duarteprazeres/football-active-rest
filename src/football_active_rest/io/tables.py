"""Auxiliary SkillCorner tables: phases of play, dynamic events and league aggregates.

NOTE (why it exists): these files have to be loaded with pandas, but the logic
used to live only in the notebook. Here it lives once, with minimal validation, for the rest of the package to use.
"""
from __future__ import annotations

import pandas as pd

from football_active_rest.config import Paths

# Columns the rest of the package uses from `phases_of_play`: if they are missing, it is better to fail right away.
_PHASE_COLUMNS = (
    "period", "frame_start", "frame_end", "attacking_side", "team_in_possession_id",
    "team_in_possession_phase_type", "team_out_of_possession_phase_type",
)  # fmt: skip

# Short name -> file of the league aggregates (PSV99, HSR, sprints...). All have `player_id`.
_AGGREGATES = {
    "physical": "aus1league_physicalaggregates_20242025.csv",
    "passing": "aus1league_passingaggregates_20242025.csv",
    "obr": "aus1league_obraggregates_20242025.csv",
}


# WHAT IT DOES: reads the phases of play of ONE match (build_up, create, finish, defensive blocks...).
# WHY: the preprocessing defines the game moments from them (and not from the tracking possession flag).
# INPUT -> OUTPUT: match id -> DataFrame with one row per phase; fails if any used column is missing.
def load_phases(match_id: int, paths: Paths | None = None) -> pd.DataFrame:
    paths = paths or Paths()
    df = pd.read_csv(paths.raw_match(match_id) / f"{match_id}_phases_of_play.csv")
    missing = [c for c in _PHASE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"phases_of_play of match {match_id} lacks columns {missing}")
    return df


# WHAT IT DOES: reads the dynamic events of ONE match (passing_option, player_possession, on_ball_engagement,
#            off_ball_run), with their ~322 columns.
# `low_memory=False` stops pandas from guessing types by blocks (the columns have many empty values).
# INPUT -> OUTPUT: match id -> DataFrame of events.
def load_dynamic_events(match_id: int, paths: Paths | None = None) -> pd.DataFrame:
    paths = paths or Paths()
    return pd.read_csv(paths.raw_match(match_id) / f"{match_id}_dynamic_events.csv", low_memory=False)


# WHAT IT DOES: reads a table of league aggregates (406 players): 'physical', 'passing' or 'obr'.
# WHY: league-level validation, joining by `player_id` with the interim tables.
# INPUT -> OUTPUT: table name -> DataFrame with one row per player.
def load_aggregates(kind: str = "physical", paths: Paths | None = None) -> pd.DataFrame:
    if kind not in _AGGREGATES:
        raise ValueError(f"kind must be one of {sorted(_AGGREGATES)}, got {kind!r}")
    paths = paths or Paths()
    return pd.read_csv(paths.raw / "aggregates" / _AGGREGATES[kind])
