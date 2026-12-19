"""Capability matrix per kloppy provider, tested with synthetic in-memory datasets and with kloppy's EPTS fixture.

NOTE: nothing here downloads data. `make_dataset` builds a minimal `TrackingDataset` with the kloppy 3.19 API; other tests
(`test_metrica_e2e.py`) reuse it.
"""
import pathlib
from datetime import timedelta

import pytest

kloppy = pytest.importorskip("kloppy")
from kloppy.domain import (  # noqa: E402
    DatasetFlag, Ground, Metadata, Orientation, Period, Player, PlayerData, PositionType, Provider, Point, Point3D, Team,
    TrackingDataset, build_coordinate_system,
)
from kloppy.domain import Frame  # noqa: E402

from football_active_rest.config import FRAME_RATE_HZ, ROLE_TO_POSITION_GROUP  # noqa: E402
from football_active_rest.io import capabilities as caps  # noqa: E402
from football_active_rest.io.capabilities import (  # noqa: E402
    LWB_RWB_LIMITATION, NO, PARTIAL, PLANNED, PROVIDER_PROFILES, YES, capabilities, provider_matrix,
)
from football_active_rest.io.kloppy_adapter import from_kloppy  # noqa: E402

_BY_CODE = {p.code: p for p in PositionType}
# kloppy 3.19 role codes that `ROLE_TO_POSITION_GROUP` does not know (after the ST -> CF translation). Pinned on purpose:
# if the role table of `config.py` starts covering them, this test warns you to update the matrix and the README.
KLOPPY_CODES_WITHOUT_GROUP = frozenset({
    "UNK", "DEF", "FB", "MID", "CDM", "CM", "LCM", "RCM", "LAM", "CAM", "RAM", "WM", "ATT",
})  # fmt: skip


# WHAT IT DOES: builds a synthetic TrackingDataset: 2 teams, one player per role in `roles`, `n_frames` frames in one period.
# PARAMETERS: `provider`, `frame_rate`, `possession` (fraction of frames with possession, 0 = never), `roles` (kloppy codes; None = Unknown),
#   `ball_z`, `ids` ("int" or "text") and `speed_ms` (all players move at this speed in +x).
def make_dataset(provider=Provider.SECONDSPECTRUM, frame_rate=10.0, possession=1.0, roles=("GK", "CB", "ST"), ball_z=True, n_frames=60,
                 ids="int", speed_ms=0.5):
    cs = build_coordinate_system(Provider.SECONDSPECTRUM, pitch_length=105, pitch_width=68)  # metric, origin at the centre; `provider` is only the label
    teams = {g: Team(team_id=(1 if g == Ground.HOME else 2) if ids == "int" else g.value, name=g.value, ground=g) for g in (Ground.HOME, Ground.AWAY)}
    players = []
    for ground, team in teams.items():
        for k, code in enumerate(roles):
            pid = (100 * team.team_id + k) if ids == "int" else f"{ground.value}_{k}"
            pos = _BY_CODE[code] if code else PositionType.Unknown
            p = Player(player_id=str(pid), team=team, jersey_no=k + 1, starting=True, starting_position=pos)
            team.players.append(p)
            players.append((p, k))
    period = Period(id=1, start_timestamp=timedelta(0), end_timestamp=timedelta(seconds=n_frames / frame_rate))
    every = int(round(1 / possession)) if possession else 0
    records = []
    for i in range(n_frames):
        t = i / frame_rate
        owner = teams[Ground.HOME] if every and i % every == 0 else None
        data = {p: PlayerData(coordinates=Point(x=-10.0 + 3.0 * k + speed_ms * t, y=-5.0 * (1 if p.team.ground == Ground.HOME else -1) + k)) for p, k in players}
        z = 0.0 if ball_z else None
        records.append(Frame(period=period, timestamp=timedelta(seconds=t), statistics=[], ball_owning_team=owner, ball_state=None,
                             frame_id=i + 1, players_data=data, other_data={}, ball_coordinates=Point3D(x=1.0, y=2.0, z=z)))  # fmt: skip
    flags = DatasetFlag.BALL_OWNING_TEAM if possession else DatasetFlag(0)
    meta = Metadata(periods=[period], teams=list(teams.values()), coordinate_system=cs, pitch_dimensions=cs.pitch_dimensions,
                    orientation=Orientation.HOME_AWAY, flags=flags, provider=provider, frame_rate=frame_rate)  # fmt: skip
    return TrackingDataset(metadata=meta, records=records)


# TEST: the providers of the matrix exist in kloppy; only SkillCorner has its own reader and carries the LWB/RWB limitation.
def test_provider_matrix_rows():
    assert set(PROVIDER_PROFILES) <= {p.name for p in Provider}
    rows = {r["provider"]: r for r in provider_matrix()}
    assert rows["SKILLCORNER"]["native_reader"] == "yes" and "LWB/RWB" in rows["SKILLCORNER"]["note"]
    assert all(r["native_reader"] == "no" for n, r in rows.items() if n != "SKILLCORNER")
    assert rows["METRICA"]["possession"] == "no" and rows["TRACAB"]["possession"] == "unknown"
    assert PROVIDER_PROFILES["SKILLCORNER"].note == LWB_RWB_LIMITATION


# TEST: tracking + possession + roles (e.g. SkillCorner via kloppy): rests and roles yes, confidence only 1, moments "planned"
#   until the function exists, and no refitting of models.
def test_skillcorner_like_with_possession():
    c = capabilities(make_dataset(provider=Provider.SKILLCORNER))
    assert c.provider == "SKILLCORNER" and c.has_possession and c.has_ball_z and not c.has_detection_flag
    assert c.level("speed_and_rest") == YES and not c.needs_resampling
    assert c.level("confidence") == PARTIAL
    assert c.level("position_groups") == YES and c.unmapped_roles == ()
    exists = caps._moments_from_possession_exists()
    assert c.level("moments") == (PARTIAL if exists else PLANNED)
    assert c.level("vr_and_co") == c.level("moments")
    assert c.level("refit_models") == NO and c.level("skillcorner_events") == NO
    assert LWB_RWB_LIMITATION in c.warnings
    assert set(c.features) == set(caps.FEATURES)


# TEST: Metrica without possession or roles, at 25 Hz: only rests (with resampling); no moments, VR or opportunity cost.
def test_metrica_like_only_tracking():
    c = capabilities(make_dataset(provider=Provider.METRICA, frame_rate=25.0, possession=0.0, roles=("GK", None, None), ball_z=False))
    assert not c.has_possession and not c.has_ball_z and c.needs_resampling and c.frame_rate_hz == 25.0
    assert c.level("speed_and_rest") == PARTIAL
    assert c.level("position_groups") == NO and c.unmapped_roles == ("UNK",)
    assert c.level("moments") == NO and c.level("vr_and_co") == NO
    text = " | ".join(c.warnings)
    assert "25 Hz" in text and "UNK" in text and "add_position_group" in text


# TEST: StatsPerform with only ball state (no possession) but with known roles: position groups yes, moments no.
def test_statsperform_like_roles_without_possession():
    c = capabilities(make_dataset(provider=Provider.STATSPERFORM, possession=0.0, roles=("GK", "LCB", "RB", "AM", "RW", "ST")))
    assert c.level("position_groups") == YES and c.level("moments") == NO and c.level("vr_and_co") == NO
    assert c.level("speed_and_rest") == YES


# TEST: partially unknown roles give "partial"; a rare possession (< 10% of frames) does not count as possession.
def test_partial_roles_and_rare_possession():
    c = capabilities(make_dataset(roles=("GK", "CB", "CM", "ST"), possession=0.05))
    assert c.level("position_groups") == PARTIAL and c.unmapped_roles == ("CM",)
    assert not c.has_possession and c.level("moments") == NO
    assert c.level("vr_and_co") == NO


def test_ball_height_and_unknown_frame_rate():
    c = capabilities(make_dataset(ball_z=False))
    assert not c.has_ball_z
    ds = make_dataset()
    ds.metadata.frame_rate = None
    c = capabilities(ds)
    assert c.frame_rate_hz is None and c.level("speed_and_rest") == PARTIAL and any("unknown" in w for w in c.warnings)


def test_empty_dataset_is_an_error():
    ds = make_dataset()
    ds.records = []
    with pytest.raises(ValueError, match="no frames"):
        capabilities(ds)


# TEST: the frame sampling does not break with long datasets (more than 2000 frames).
def test_long_dataset_is_sampled():
    c = capabilities(make_dataset(n_frames=4500))
    assert c.n_frames == 4500 and c.has_possession


# TEST: the adapter accepts the same datasets, with numeric or text ids, and the frame rate is left out of the table.
@pytest.mark.parametrize("ids", ["int", "text"])
def test_adapter_accepts_the_synthetic_datasets(ids):
    df = from_kloppy(make_dataset(ids=ids), 1)
    assert len(df) == 60 * 6 and df["is_detected"].isna().all()
    assert (df["player_id"].dtype.kind == "i") == (ids == "int")


# TEST: role table. Every kloppy code either has a group or is in the list pinned above (ST enters as CF).
def test_kloppy_role_codes_vs_position_groups():
    from football_active_rest.config import KLOPPY_TO_PACKAGE_ROLE

    codes = {KLOPPY_TO_PACKAGE_ROLE.get(p.code, p.code) for p in PositionType}
    without_group = frozenset(c for c in codes if c not in ROLE_TO_POSITION_GROUP)
    assert without_group == KLOPPY_CODES_WITHOUT_GROUP
    c = capabilities(make_dataset(roles=("GK", "ST", "LWB")))
    assert c.level("position_groups") == YES  # ST -> CF and LWB have a group


# TEST: real kloppy fixture (Metrica EPTS, 25 Hz, no possession, Unknown roles), if it comes in site-packages.
def test_real_epts_fixture():
    base = pathlib.Path(kloppy.__file__).parent / "tests" / "files"
    meta, raw = base / "epts_metrica_metadata.xml", base / "epts_metrica_tracking.txt"
    if not (meta.is_file() and raw.is_file()):
        pytest.skip("kloppy test fixtures are not installed")
    from kloppy import metrica

    ds = metrica.load_tracking_epts(meta_data=str(meta), raw_data=str(raw))
    c = capabilities(ds)
    assert c.provider == "METRICA" and c.frame_rate_hz == 25.0 and c.needs_resampling and FRAME_RATE_HZ != 25
    assert not c.has_possession and not c.has_detection_flag
    assert c.level("moments") == NO and c.level("vr_and_co") == NO
    assert c.level("position_groups") == NO and "UNK" in c.unmapped_roles
