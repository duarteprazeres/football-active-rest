"""SkillCorner reader: raw files -> one Parquet per match.

NOTE (why there is a dedicated reader instead of only kloppy): the kloppy SkillCorner parser
drops `is_detected`, the flag that says whether the player was really seen
by the camera or whether the position is extrapolated (~41% of the rows!). Without it, the preprocessing
cannot estimate the confidence of each speed. Other providers use
`kloppy_adapter.py`.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from football_active_rest.config import Paths
from football_active_rest.io.schema import apply_schema
from football_active_rest.orientation import normalise_orientation

# The tracking writes possession as text; we store 'home'/'away' (as in the `team` column).
_POSSESSION = {"home team": "home", "away team": "away"}


# WHAT IT IS: a "card" with the essentials of the match.json: who is the home and the away team, which way the home team
#          attacks in each period, the pitch size and the squad (player -> team and position).
# WHY: to group these data in a single object instead of passing 6 loose variables between functions.
@dataclass(frozen=True)
class MatchMeta:
    """What we need from the match.json: who is the home team, which way it attacks, and the squad."""

    match_id: int
    home_team_id: int
    away_team_id: int
    home_team_side: tuple[str, ...]
    pitch_length: float
    pitch_width: float
    #: one row per squad player: player_id, team_id, team, role (static, from the match.json)
    players: pd.DataFrame


# WHAT IT DOES: reads the match.json and returns the MatchMeta.
# WHY: the tracking file only has player ids; the team and position of each one come from here.
# INPUT -> OUTPUT: path of the match.json -> MatchMeta.
def load_match_meta(path: str | Path) -> MatchMeta:
    with open(path, encoding="utf-8") as f:
        m = json.load(f)
    home, away = m["home_team"]["id"], m["away_team"]["id"]
    players = pd.DataFrame(
        {
            "player_id": [p["id"] for p in m["players"]],
            "team_id": [p["team_id"] for p in m["players"]],
            "role": [p["player_role"]["acronym"] for p in m["players"]],
        }
    )
    # the tracking only says "player_id"; the team and role come from here
    players["team"] = np.where(players["team_id"] == home, "home", "away")
    return MatchMeta(
        match_id=int(m["id"]),
        home_team_id=home,
        away_team_id=away,
        home_team_side=tuple(m["home_team_side"]),
        pitch_length=float(m["pitch_length"]),
        pitch_width=float(m["pitch_width"]),
        players=players,
    )


# WHAT IT DOES: reads the tracking file (.jsonl) and "flattens" it: each player of each frame becomes a row.
# WHY: the original has the 22 players nested in each frame, which is slow to process. A flat table
#           reads in seconds. Discards frames without a period or without players. No smoothing (that belongs to the preprocessing).
# HOW: joins team and position from the match.json; raises an error if a player appears that is not in the squad.
# INPUT -> OUTPUT: path of the jsonl + MatchMeta -> player-frame DataFrame in ORIGINAL coordinates.
def read_tracking(path: str | Path, meta: MatchMeta) -> pd.DataFrame:
    """Reads `*_tracking_extrapolated.jsonl` into a player-frame table (RAW coordinates).

    NOTE: the file has one frame per line, with the 22 players nested. Here
    we "flatten": each player of each frame becomes a row. Frames without a
    period or without players (before the whistle, half-time, camera failures) are
    discarded. No smoothing or derivatives (that belongs to the preprocessing).
    """
    cols: dict[str, list] = {k: [] for k in ("frame", "period", "player_id", "x", "y", "is_detected", "ball_x", "ball_y", "ball_z", "ball_is_detected", "possession_team")}
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            players = d["player_data"]
            if d["period"] is None or not players:
                continue
            n = len(players)
            ball = d["ball_data"]
            # the frame data (period, ball, possession) repeats for each of the n players
            cols["frame"].extend([d["frame"]] * n)
            cols["period"].extend([d["period"]] * n)
            cols["player_id"].extend(p["player_id"] for p in players)
            cols["x"].extend(p["x"] for p in players)
            cols["y"].extend(p["y"] for p in players)
            cols["is_detected"].extend(bool(p["is_detected"]) for p in players)
            cols["ball_x"].extend([ball["x"]] * n)
            cols["ball_y"].extend([ball["y"]] * n)
            cols["ball_z"].extend([ball.get("z")] * n)  # ball height (m); comes empty if the file does not carry it
            cols["ball_is_detected"].extend([bool(ball["is_detected"])] * n)
            cols["possession_team"].extend([_POSSESSION.get(d["possession"]["group"])] * n)

    df = pd.DataFrame(cols)
    # float32 is enough (precision of ~1 mm at these distances) and the table gets smaller
    df["x"] = df["x"].astype("float32")
    df["y"] = df["y"].astype("float32")
    df["ball_x"] = df["ball_x"].astype("float32")
    df["ball_y"] = df["ball_y"].astype("float32")
    df["ball_z"] = df["ball_z"].astype("float32")
    # joins team and role; `many_to_one` fails if the squad has the same player twice
    df = df.merge(meta.players, on="player_id", how="left", validate="many_to_one")
    unknown = df.loc[df["team_id"].isna(), "player_id"].unique()
    if len(unknown):
        raise ValueError(f"player ids in tracking but not in match.json: {unknown.tolist()}")
    df["match_id"] = meta.match_id
    return df


# WHAT IT DOES: converts ONE whole match: reads the raw files, normalises the direction and writes
#            data/interim/{id}.parquet. It is the main function of the conversion step.
# GUARANTEES: idempotent (running it twice gives the same file) and atomic (writes to a .tmp and only then renames).
# `force=False` skips matches already converted.
# INPUT -> OUTPUT: match id -> path of the Parquet created.
def convert_match(match_id: int, paths: Paths | None = None, force: bool = True) -> Path:
    """raw/{id}/*  ->  interim/{id}.parquet (normalised orientation). Idempotent.

    NOTE (idempotent = running it twice gives the same): stable ordering, fixed types
    and no timestamp in the file, so the bytes are identical (there is a test).
    The write is atomic: it writes to `.tmp` and only then renames, so that an
    interruption halfway never leaves a corrupted Parquet.
    `force=False` skips matches already converted.
    """
    paths = paths or Paths()
    out = paths.interim_file(match_id)
    if out.exists() and not force:
        return out
    raw = paths.raw_match(match_id)
    meta = load_match_meta(raw / f"{match_id}_match.json")
    df = read_tracking(raw / f"{match_id}_tracking_extrapolated.jsonl", meta)
    df = apply_schema(normalise_orientation(df, meta.home_team_side))

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False, compression="zstd", engine="pyarrow")
    os.replace(tmp, out)
    return out


# WHAT IT DOES: reads the Parquet of a match into a DataFrame.
# WHY: it is the entry point of the later stages. `columns` allows reading only the needed columns
#           (the big advantage of Parquet: it does not read the rest from disk).
# INPUT -> OUTPUT: match id -> normalised player-frame table.
def load_interim(match_id: int, paths: Paths | None = None, columns: list[str] | None = None) -> pd.DataFrame:
    """Reads the Parquet of a match. `columns` allows reading only the needed columns (the big advantage of Parquet)."""
    paths = paths or Paths()
    return pd.read_parquet(paths.interim_file(match_id), columns=columns)
