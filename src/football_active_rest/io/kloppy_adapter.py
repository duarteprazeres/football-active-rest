"""Bridge from any kloppy dataset to the schema of the interim table.

NOTE (what it is for): it is what gives the package its open-source potential.
Anyone with Metrica, Second Spectrum, etc. tracking loads it with
kloppy and calls `from_kloppy`; they get the same table and can use the whole pipeline.
Limitation: kloppy does not carry the extrapolation flag, so `is_detected`
stays empty (<NA>) and downstream code must read "empty" as "unknown confidence".
"""
from __future__ import annotations

import pandas as pd

from football_active_rest.config import INTERIM_COLUMNS, KLOPPY_TO_PACKAGE_ROLE
from football_active_rest.io.schema import apply_schema


# WHAT IT DOES: converts a kloppy tracking dataset (from any provider) into our interim table.
# WHY: this way the package works with Metrica, Second Spectrum, etc., and not only SkillCorner (open-source potential).
# LIMITATION: kloppy does not carry the extrapolation flag, so `is_detected` stays empty.
# INPUT -> OUTPUT: kloppy TrackingDataset + match id -> DataFrame with the columns of INTERIM_COLUMNS.
def from_kloppy(dataset, match_id: int) -> pd.DataFrame:
    """Converts a kloppy `TrackingDataset` to the interim schema.

    The dataset is transformed to metric coordinates centred on the centre spot,
    with the home team always attacking towards +x: the same convention as the SkillCorner reader
    (see `orientation.py`). On the pilot match the two paths give identical x, y.
    """
    from kloppy.domain import Orientation, Provider

    # SECONDSPECTRUM = metric system with origin at the centre; STATIC_HOME_AWAY = home always attacks +x
    ds = dataset.transform(
        to_coordinate_system=Provider.SECONDSPECTRUM,
        to_orientation=Orientation.STATIC_HOME_AWAY,
    )
    team_ids = {t.ground.value: t.team_id for t in ds.metadata.teams}
    rows = []
    for fr in ds.records:
        if fr.period is None or not fr.players_data:
            continue
        ball = fr.ball_coordinates
        poss = fr.ball_owning_team.ground.value if fr.ball_owning_team else None
        # ball height: only exists if the provider gives it (Point3D). `is not None` and not `or`, because z = 0.0 (ball on the ground) is valid
        z = getattr(ball, "z", None) if ball else None
        ball_z = float("nan") if z is None else z
        for player, pdata in fr.players_data.items():
            if pdata.coordinates is None:
                continue
            code = getattr(player.starting_position, "code", None)
            code = KLOPPY_TO_PACKAGE_ROLE.get(code, code)
            rows.append(
                (
                    match_id, fr.frame_id, fr.period.id, player.player_id,
                    team_ids[player.team.ground.value], player.team.ground.value, code,
                    pdata.coordinates.x, pdata.coordinates.y, pd.NA,
                    ball.x if ball else float("nan"), ball.y if ball else float("nan"),
                    ball_z, pd.NA, poss,
                )
            )  # fmt: skip
    df = pd.DataFrame(rows, columns=[c for c in INTERIM_COLUMNS if c != "batch"])  # the batch is added by `apply_schema`
    if df.empty:
        raise ValueError("kloppy dataset has no frames with player coordinates")
    # (the schema converts the ids by whole column: see schema.apply_schema)
    return apply_schema(df, nullable_flags=True)
