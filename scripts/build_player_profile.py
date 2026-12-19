"""Passing and opportunity-cost models: data/processed/frames.parquet -> data/processed/player_profile.parquet (physical profile per player).

NOTE: processes one match at a time (`frames.parquet` has one row group per match) and only keeps the eligible
frames (whole 11-frame window detected), so it never holds the 19 million rows in memory.
`--exclude-match ID` leaves one match out (basis of the cross-validation); in that case it does not write the file.
Prints the medians per position and the comparison of `v_max` with the PSV99 of the league aggregates.
"""
import argparse
import json

import pandas as pd
import pyarrow.parquet as pq

from football_active_rest.config import MATCH_IDS, Paths
from football_active_rest.player_profile import eligible_frames, estimate_profiles

COLUMNS = ["match_id", "player_id", "period", "frame", "is_detected", "valid", "speed", "acc", "position_group"]


# WHAT IT DOES: reads the eligible frames of all matches (except `exclude`), only with what the estimation needs.
# INPUT -> OUTPUT: paths + id of a match to exclude (optional) -> table (player_id, position_group, speed, acc).
def load_eligible(paths: Paths, exclude: int | None = None) -> pd.DataFrame:
    pf = pq.ParquetFile(paths.processed / "frames.parquet")
    parts = []
    for i in range(pf.num_row_groups):
        d = pf.read_row_group(i, columns=COLUMNS).to_pandas()
        if exclude is not None and int(d["match_id"].iloc[0]) == exclude:
            continue
        d = d.loc[d["position_group"].notna()]  # goalkeepers out
        parts.append(d.loc[eligible_frames(d).to_numpy(), ["player_id", "position_group", "speed", "acc"]])
    return pd.concat(parts, ignore_index=True)


# WHAT IT DOES: SkillCorner PSV99 (km/h) of each tracked player, linking by (team, date of birth).
# WHY: cross-check of `v_max`; the PSV99 comes from SkillCorner physical processing and is not directly comparable.
# INPUT -> OUTPUT: paths -> Series psv99 indexed by player_id (only the players found).
def psv99_by_player(paths: Paths) -> pd.Series:
    agg = pd.read_csv(paths.raw / "aggregates" / "aus1league_physicalaggregates_20242025.csv")
    agg = agg.drop_duplicates(["team_id", "player_birthdate"]).set_index(["team_id", "player_birthdate"])["psv99"]
    rows = []
    for mid in MATCH_IDS:
        m = json.load(open(paths.raw_match(mid) / f"{mid}_match.json"))
        rows += [(p["id"], p["team_id"], p["birthday"]) for p in m["players"]]
    ids = pd.DataFrame(rows, columns=["player_id", "team_id", "birthday"]).drop_duplicates("player_id")
    ids["psv99"] = [agg.get((t, b)) for t, b in zip(ids["team_id"], ids["birthday"])]
    return ids.dropna(subset=["psv99"]).set_index("player_id")["psv99"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--exclude-match", type=int, default=None, help="leaves this match out (does not write the file)")
    args = ap.parse_args()
    paths = Paths()
    prof = estimate_profiles(load_eligible(paths, args.exclude_match), eligible=True)
    print(f"{len(prof)} outfield players; {int(prof['shrunk'].sum())} with the position profile (few eligible frames)")
    solid = prof[~prof["shrunk"]]
    print("\nMedians per position (players with enough frames):")
    print(solid.groupby("position_group", observed=True)[["v_max", "a0", "d_max"]].median().round(2).to_string())
    print(f"\nOverall: v_max {solid['v_max'].median():.2f} m/s ({solid['v_max'].median() * 3.6:.1f} km/h), a0 {solid['a0'].median():.2f} m/s², d_max {solid['d_max'].median():.2f} m/s²")
    psv = psv99_by_player(paths)
    both = solid.set_index("player_id").join(psv.rename("psv99_kmh"), how="inner")
    if len(both):
        diff = (both["v_max_raw"] - both["psv99_kmh"] / 3.6).abs()
        print(f"\nvs PSV99 ({len(both)} linked players): v_max_raw median {both['v_max_raw'].median():.2f} m/s, PSV99 median {both['psv99_kmh'].median() / 3.6:.2f} m/s, MAE {diff.mean():.2f} m/s")
    if args.exclude_match is None:
        out = paths.processed / "player_profile.parquet"
        prof.to_parquet(out, index=False)
        print(f"\nWritten {out}")


if __name__ == "__main__":
    main()
