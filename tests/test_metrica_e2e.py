"""E2E with Metrica (open sample match, EPTS): kloppy -> from_kloppy -> kinematics -> extract_rest_periods.

The real-data test (`@pytest.mark.data`) needs a 2-MINUTE EXCERPT stored in `tests/fixtures/metrica_excerpt/`
and is skipped if it does not exist. To create it (NEEDS A NETWORK; ~2 min = 3,000 frames at 25 Hz):

    mkdir -p tests/fixtures/metrica_excerpt && cd tests/fixtures/metrica_excerpt
    B=https://raw.githubusercontent.com/metrica-sports/sample-data/master/data/Sample_Game_3
    curl -fsSL "$B/Sample_Game_3_metadata.xml" -o Sample_Game_3_metadata.xml
    curl -fsSL "$B/Sample_Game_3_tracking.txt" | head -n 3000 > Sample_Game_3_tracking.txt

(Before adding it to the repository, confirm that kloppy reads it: `kloppy.metrica.load_tracking_epts(meta_data=..., raw_data=...)`, and
the licence of the Metrica sample match.)

Three limitations of the package that this test makes visible (none of them is fixed here):
  1. Metrica comes at 25 Hz and the pipeline assumes 10 Hz: `resample_to_10hz` (below) does the resampling in the test.
  2. Roles come as Unknown ("UNK") and `add_position_group` blows up on them: the test assigns a neutral role (DM) to the
     outfield players; the package does not infer roles.
  3. `add_kinematics` converts `player_id` to int64 and blows up on text ids (Metrica: "Track_1"): the corresponding
     synthetic test is marked xfail; the real test swaps the ids for integers and says so.
The synthetic test (always runs) uses the same chain over an in-memory dataset, so the logic is validated even without the excerpt.
"""
import pathlib

import numpy as np
import pandas as pd
import pytest

kloppy = pytest.importorskip("kloppy")
from kloppy.domain import Provider  # noqa: E402

from football_active_rest.config import FRAME_RATE_HZ, MIN_REST_S, REST_SPEED_KMH  # noqa: E402
from football_active_rest.io.capabilities import capabilities  # noqa: E402
from football_active_rest.io.kloppy_adapter import from_kloppy  # noqa: E402
from football_active_rest.preprocessing import add_kinematics, add_position_group  # noqa: E402
from football_active_rest.rest import extract_rest_periods  # noqa: E402

from tests.test_kloppy_matrix import make_dataset  # noqa: E402

EXCERPT = pathlib.Path(__file__).parent / "fixtures" / "metrica_excerpt"
NEUTRAL_ROLE = "DM"  # neutral role only for the test (the package does not infer roles)


# WHAT IT DOES: resamples the interim table from `hz` to 10 Hz, to the nearest frame, per period; renumbers the frames 1, 2, ...
# WHY: the pipeline assumes 10 fps (derivatives, confidence, rest duration). It lives in the test because the package does not have
#   resampling yet (a possible addition: `io.resample_to_10hz`).
def resample_to_10hz(df: pd.DataFrame, hz: float) -> pd.DataFrame:
    parts = []
    for _, block in df.groupby("period", sort=True):
        first, last = block["frame"].min(), block["frame"].max()
        k = np.arange(int(np.floor((last - first) / hz * FRAME_RATE_HZ)) + 1)
        source = first + np.rint(k * hz / FRAME_RATE_HZ).astype(int)
        new_id = pd.Series(k + 1, index=source)
        picked = block[block["frame"].isin(source)].copy()
        picked["frame"] = picked["frame"].map(new_id).astype("int32")
        parts.append(picked)
    return pd.concat(parts, ignore_index=True)


# WHAT IT DOES: the E2E chain. `ids_as_int` swaps text ids for integers (works around limitation 3 at the top of the file).
def run_chain(dataset, ids_as_int: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = from_kloppy(dataset, 1)
    df = resample_to_10hz(df, dataset.metadata.frame_rate)
    if ids_as_int:
        df["player_id"] = pd.factorize(df["player_id"].astype(str))[0].astype("int32")
    outfield = df["role"] != "GK"
    df["role"] = df["role"].astype(object).where(~outfield, NEUTRAL_ROLE)
    frames = add_position_group(add_kinematics(df))
    frames["moment"] = pd.Categorical([None] * len(frames), categories=["off_org"])  # no moments: Metrica carries no possession
    return frames, extract_rest_periods(frames)


def _assert_valid_rests(frames: pd.DataFrame, rest: pd.DataFrame) -> None:
    assert len(rest) > 0
    assert (rest["duration"] >= MIN_REST_S - 1e-9).all()
    assert (rest["mean_speed"] * 3.6 <= REST_SPEED_KMH + 1e-3).all()
    assert np.isfinite(rest[["mean_speed", "mean_conf", "duration"]].to_numpy()).all()
    assert (rest["mean_conf"] == 1.0).all()  # no extrapolation flag: confidence 1
    assert (rest["role"] == NEUTRAL_ROLE).all()  # goalkeeper is left out
    assert frames["speed"].notna().any()


# TEST (always runs): the chain over a synthetic "Metrica" dataset at 25 Hz with integer ids: everyone moves at 0.5 m/s (1.8 km/h),
#   so each outfield player is ONE rest of the whole excerpt, with confidence 1 and the goalkeeper left out.
def test_synthetic_chain_25hz_int_ids():
    ds = make_dataset(provider=Provider.METRICA, frame_rate=25.0, possession=0.0, roles=("GK", None, None), n_frames=500, speed_ms=0.5)
    assert capabilities(ds).needs_resampling
    frames, rest = run_chain(ds, ids_as_int=False)
    _assert_valid_rests(frames, rest)
    assert len(rest) == 4  # 2 outfield players per team
    assert rest["duration"].between(15.0, 20.0).all()  # 500 frames at 25 Hz = 20 s (minus the filter edges)
    assert np.allclose(rest["mean_speed"], 0.5, atol=0.05)


# TEST (always runs): the resampling gives exactly 10 Hz (consecutive frames, period by period).
def test_resample_to_10hz_is_consecutive():
    ds = make_dataset(provider=Provider.METRICA, frame_rate=25.0, possession=0.0, roles=("GK", "CB"), n_frames=250)
    out = resample_to_10hz(from_kloppy(ds, 1), 25.0)
    per_player = out[out["player_id"] == out["player_id"].iloc[0]].sort_values("frame")
    assert per_player["frame"].tolist() == list(range(1, 101))  # 10 s at 10 Hz
    assert abs(per_player["x"].diff().dropna().mean() - 0.05) < 2e-3  # 0.5 m/s * 0.1 s (the nearest frame gives a jitter of +-0.01 m)


# TEST (known limitation): text ids (real Metrica: "Track_1") blow up in add_kinematics. xfail with the exact cause.
@pytest.mark.xfail(raises=ValueError, reason="add_kinematics casts player_id to int64 (limitation 3 in the module docstring)")
def test_synthetic_chain_with_text_ids_is_a_known_failure():
    ds = make_dataset(provider=Provider.METRICA, frame_rate=25.0, possession=0.0, roles=("GK", None), n_frames=250, ids="text")
    run_chain(ds, ids_as_int=False)


# FIXTURE: the 2-minute excerpt; skips the test if it has not been created yet.
@pytest.fixture(scope="module")
def excerpt_dataset():
    meta, raw = EXCERPT / "Sample_Game_3_metadata.xml", EXCERPT / "Sample_Game_3_tracking.txt"
    if not (meta.is_file() and raw.is_file()):
        pytest.skip("Metrica excerpt not found in tests/fixtures/metrica_excerpt/ (see the command at the top of this file)")
    from kloppy import metrica

    return metrica.load_tracking_epts(meta_data=str(meta), raw_data=str(raw))


# TEST (real data, needs the excerpt): real Metrica, from kloppy to the rest periods, finite values.
@pytest.mark.data
def test_metrica_excerpt_end_to_end(excerpt_dataset):
    c = capabilities(excerpt_dataset)
    assert c.provider == "METRICA" and c.frame_rate_hz == 25.0 and not c.has_possession
    frames, rest = run_chain(excerpt_dataset, ids_as_int=True)  # text ids -> integers (limitation 3)
    assert 100 <= frames.groupby("player_id")["frame"].count().max() / FRAME_RATE_HZ <= 125  # ~2 min at 10 Hz
    _assert_valid_rests(frames, rest)
