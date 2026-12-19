"""Type contract of the interim table, shared by the SkillCorner reader and the kloppy adapter.

NOTE (why it exists): the audit found the same schema written in two places with different
types (the adapter returned int64/float64/str, the reader int32/float32/category). A single
place guarantees that the two routes give tables with the SAME types.
"""
from __future__ import annotations

import pandas as pd

from football_active_rest.config import INTERIM_COLUMNS
from football_active_rest.provenance import add_batch

# Fixed types. float32 is enough for positions (precision of ~1 mm at these distances) and reduces the size.
INTERIM_DTYPES: dict[str, str] = {
    "match_id": "int32",
    "frame": "int32",
    "period": "int8",
    "x": "float32",
    "y": "float32",
    "ball_x": "float32",
    "ball_y": "float32",
    "ball_z": "float32",
}


# WHAT IT DOES: sorts the table (by frame, then player) and applies the contract types and the column order.
# WHY: this is what makes the conversion idempotent (same input -> same bytes) and the table small.
# `nullable_flags=True` (kloppy adapter): is_detected/ball_is_detected become booleans that admit empty (<NA>),
#   because kloppy does not say whether the position was extrapolated. In the SkillCorner reader they are plain bool.
# INPUT -> OUTPUT: table with the columns of INTERIM_COLUMNS (any types) -> table with fixed types.
def apply_schema(df: pd.DataFrame, nullable_flags: bool = False) -> pd.DataFrame:
    df = df.copy()
    # Ids: integers if ALL are numeric (SkillCorner); text for all otherwise (other providers).
    # Decided per whole column, never row by row, so the sort does not blow up with mixed types.
    for col in ("player_id", "team_id"):
        as_text = df[col].astype(str)
        df[col] = as_text.astype("int32") if as_text.str.fullmatch(r"\d+").all() else as_text
    df = df.sort_values(["frame", "player_id"], kind="stable").reset_index(drop=True)
    df = df.astype(INTERIM_DTYPES)
    flag = "boolean" if nullable_flags else "bool"
    df["is_detected"] = df["is_detected"].astype(flag)
    df["ball_is_detected"] = df["ball_is_detected"].astype(flag)
    df["team"] = df["team"].astype("category")
    df["possession_team"] = df["possession_team"].astype("category")
    df = add_batch(df)  # batch of the match (empty outside the 20 study matches, e.g. other providers)
    return df[list(INTERIM_COLUMNS)]
