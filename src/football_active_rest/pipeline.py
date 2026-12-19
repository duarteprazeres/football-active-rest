"""Preprocessing pipeline: combines kinematics, moments and rests and writes `data/processed/`.

OUTPUTS (in `Paths.processed`, or in `out_dir`):
  frames.parquet        player-frame: interim columns + position_group, vx, vy, speed, acc, valid, unseen_s, conf,
                        speed_band, moment, sub_phase, ball_state, carrier_id, passer_id, on_ball (ball.py). One row
                        group of the Parquet per match.
  rest_periods.parquet  one rest per row (see rest.REST_COLUMNS)
  moments.parquet       continuous intervals of each moment per team
  transitions.parquet   one row per change of possession in play (duration and reason the transition ended)
  reorg_reference.parquet  reorganisation thresholds used per match, team and third
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from football_active_rest.ball import attach_ball_state
from football_active_rest.config import (
    BALL_STATES, CONF_TAU_S, CONTESTED, MATCH_IDS, MIN_CONF, MOMENT_VALUES, MOMENTS, SPEED_BAND_NAMES, SUB_PHASES, Paths,
)  # fmt: skip
from football_active_rest.io import load_interim, load_phases
from football_active_rest.moments import MomentResult, attach_moments, compute_moments
from football_active_rest.provenance import add_batch
from football_active_rest.preprocessing import add_kinematics, add_position_group
from football_active_rest.rest import extract_rest_periods

OUTPUT_FILES = ("frames", "rest_periods", "moments", "transitions", "reorg_reference")


# WHAT IT IS: everything that comes out of the processing of ONE match, plus a dictionary of quality statistics.
@dataclass(frozen=True)
class ProcessedMatch:
    frames: pd.DataFrame
    rest: pd.DataFrame
    moments: pd.DataFrame
    transitions: pd.DataFrame
    reference: pd.DataFrame
    stats: dict


# WHAT IT DOES: quality statistics of ONE match (outfield players only), for the quality check of the preprocessing.
def _quality_stats(frames: pd.DataFrame, rest: pd.DataFrame) -> dict:
    f = frames.loc[frames["position_group"].notna()]
    computed = f["speed"].notna()
    return {
        "match_id": int(frames["match_id"].iloc[0]),
        "player_frames": int(len(f)),
        "pct_undetected": 100 * float((~f["is_detected"]).mean()),
        "pct_no_speed": 100 * float((~computed).mean()),
        "pct_invalid": 100 * float((~f["valid"]).mean()),  # includes those without speed
        "pct_invalid_computed": 100 * float((~f.loc[computed, "valid"]).mean()),
        "pct_conf_ge_min": 100 * float((f["conf"] >= MIN_CONF).mean()),
        "pct_with_moment": 100 * float(f["moment"].isin(MOMENTS).mean()),
        "pct_contested": 100 * float((f["moment"] == CONTESTED).mean()),
        "n_rest": int(len(rest)),
        "rest_hours": float(rest["duration"].sum() / 3600),
    }  # fmt: skip


# WHAT IT DOES: processes ONE match: reads the interim table and the phases, computes kinematics, moments and rests.
# `fixed_window_s`: fixed transition window (sensitivity); `tau_s`: confidence scale.
# INPUT -> OUTPUT: match id -> ProcessedMatch.
def process_match(
    match_id: int, paths: Paths | None = None, tau_s: float = CONF_TAU_S, fixed_window_s: float | None = None
) -> ProcessedMatch:
    paths = paths or Paths()
    interim = load_interim(match_id, paths)
    if "batch" not in interim.columns:  # Parquet predating the column
        interim = add_batch(interim)
    moments: MomentResult = compute_moments(interim, load_phases(match_id, paths), fixed_window_s)
    frames = add_kinematics(interim, tau_s=tau_s)
    frames = add_position_group(frames)
    frames = attach_ball_state(attach_moments(frames, moments))
    rest = extract_rest_periods(frames)
    return ProcessedMatch(
        frames, add_batch(rest), add_batch(moments.intervals), add_batch(moments.transitions), add_batch(moments.reference),
        add_batch(pd.DataFrame([_quality_stats(frames, rest)])).iloc[0].to_dict(),
    )  # fmt: skip


# WHAT IT DOES: processes several matches and writes the tables to `out_dir`.
# GUARANTEES: atomic write (.tmp file and then rename); `frames.parquet` is written match by match (one row
#   group per match), so memory is that of one match and `pd.read_parquet(..., filters=[("match_id","==",id)])` reads just one.
# INPUT -> OUTPUT: match ids -> table of quality statistics per match (one row per match).
def process_all(
    match_ids=MATCH_IDS,
    paths: Paths | None = None,
    out_dir: Path | None = None,
    tau_s: float = CONF_TAU_S,
    fixed_window_s: float | None = None,
    progress: bool = True,
) -> pd.DataFrame:
    paths = paths or Paths()
    out_dir = Path(out_dir) if out_dir else paths.processed
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = {name: out_dir / f"{name}.parquet.tmp" for name in OUTPUT_FILES}
    small: dict[str, list[pd.DataFrame]] = {name: [] for name in OUTPUT_FILES[1:]}
    stats = []
    writer: pq.ParquetWriter | None = None
    schema: pa.Schema | None = None
    try:
        for mid in match_ids:
            res = process_match(mid, paths, tau_s, fixed_window_s)
            table = pa.Table.from_pandas(_for_parquet(res.frames), preserve_index=False)
            if writer is None:
                schema = table.schema
                writer = pq.ParquetWriter(tmp["frames"], schema, compression="zstd")
            writer.write_table(table.cast(schema), row_group_size=len(table))  # exactly one row group per match
            for name, part in zip(OUTPUT_FILES[1:], (res.rest, res.moments, res.transitions, res.reference)):
                small[name].append(part)
            stats.append(res.stats)
            if progress:
                s = res.stats
                print(f"{mid}: {s['n_rest']} rests, {s['pct_invalid']:.3f}% invalid speed, {s['pct_with_moment']:.0f}% frames with moment", flush=True)
    finally:
        if writer is not None:
            writer.close()
    for name, parts in small.items():
        pd.concat(parts, ignore_index=True).to_parquet(tmp[name], index=False, compression="zstd")
    for name in OUTPUT_FILES:  # only renames at the end, when everything has been written
        if tmp[name].exists():
            os.replace(tmp[name], out_dir / f"{name}.parquet")
    return pd.DataFrame(stats)


# WHAT IT DOES: guarantees stable types across matches (categoricals always have the same categories, in the same order),
#            a condition for Parquet to accept one row group per match with the same schema.
def _for_parquet(frames: pd.DataFrame) -> pd.DataFrame:
    out = frames.copy()
    out["role"] = out["role"].astype(str)
    out["team"] = pd.Categorical(out["team"].astype(str), categories=["home", "away"])
    out["possession_team"] = pd.Categorical(out["possession_team"].astype(object), categories=["home", "away"])
    out["speed_band"] = pd.Categorical(out["speed_band"].astype(object), categories=list(SPEED_BAND_NAMES))
    out["moment"] = pd.Categorical(out["moment"].astype(object), categories=list(MOMENT_VALUES))
    out["ball_state"] = pd.Categorical(out["ball_state"].astype(object), categories=list(BALL_STATES))
    out["sub_phase"] = pd.Categorical(out["sub_phase"].astype(object), categories=list(SUB_PHASES))
    return out


# WHAT IT DOES: reads one of the preprocessing tables ('frames', 'rest_periods', 'moments', ...). `match_ids` and `columns`
#            read only part of the Parquet (the per-match filter uses the row groups, so it is fast).
# INPUT -> OUTPUT: table name -> DataFrame.
def load_processed(name: str, paths: Paths | None = None, match_ids=None, columns=None) -> pd.DataFrame:
    if name not in OUTPUT_FILES:
        raise ValueError(f"name must be one of {OUTPUT_FILES}, got {name!r}")
    paths = paths or Paths()
    filters = [("match_id", "in", list(match_ids))] if match_ids is not None else None
    return pd.read_parquet(paths.processed / f"{name}.parquet", columns=columns, filters=filters)
