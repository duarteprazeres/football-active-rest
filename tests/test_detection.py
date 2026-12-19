"""Tests of the rudimentary speed and the detection table (previously without any test)."""
import numpy as np
import pandas as pd

from football_active_rest.detection import detection_summary, rough_speed_kmh


# HELPER FUNCTION: a player running in a straight line at `v` m/s, with a frame every 0.1 s.
def _runner(v_ms, frames, player_id=1, match_id=1, period=1, detected=True):
    f = np.asarray(frames)
    return pd.DataFrame(
        {
            "match_id": match_id, "player_id": player_id, "period": period, "frame": f,
            "x": (f * 0.1 * v_ms).astype("float32"), "y": np.float32(0), "role": "CB", "is_detected": detected,
        }
    )  # fmt: skip


# TEST: known speed. 5 m/s = 18 km/h; catches a wrong conversion factor (the audit mutated 3.6 -> 100).
def test_constant_speed_is_exact():
    s = rough_speed_kmh(_runner(5.0, range(20)))
    assert np.allclose(s.dropna(), 18.0, atol=1e-3)
    assert s.isna().sum() == 4  # 2 frames without a window at each end


# TEST (the "45%" error): a gap of frames cannot generate a false speed.
#        Without the contiguity check, the jump crosses the gap and is divided by 0.4 s.
def test_gap_does_not_create_fake_speed():
    frames = list(range(0, 10)) + list(range(50, 60))  # 4 s without tracking between frames 9 and 50
    s = rough_speed_kmh(_runner(5.0, frames))
    assert s.max() < 18.001  # without the filter it would give ~ (40 m / 0.4 s) = 360 km/h
    assert s.isna().sum() == 8  # 2 on each side of the gap + 2 + 2 at the ends = the frames without a contiguous window


# TEST (audit): the result has the index and the ORDER of the input, even with a shuffled or repeated index.
def test_index_and_order_preserved():
    df = _runner(5.0, range(12))
    df.loc[3, "x"] = np.float32(100)  # an identifiable value
    ref = rough_speed_kmh(df)
    shuffled = df.sample(frac=1, random_state=0)
    s = rough_speed_kmh(shuffled)
    assert list(s.index) == list(shuffled.index)
    pd.testing.assert_series_equal(s.sort_index(), ref.sort_index())
    dup = pd.concat([df, df])  # repeated index (concatenating matches without ignore_index)
    assert len(rough_speed_kmh(dup)) == 2 * len(df)


# TEST (audit): the same player (same player_id) in two different matches does not mix frames.
def test_matches_are_not_mixed():
    a, b = _runner(5.0, range(10), match_id=1), _runner(5.0, range(10), match_id=2)
    s = rough_speed_kmh(pd.concat([a, b], ignore_index=True))
    assert np.allclose(s.dropna(), 18.0, atol=1e-3)
    assert s.isna().sum() == 8  # 4 per match: no window crosses the boundary between matches


# TEST: the detection table counts frames per band and computes the % detected, and ignores goalkeepers.
def test_detection_summary_bands():
    walkers = _runner(1.0, range(30), player_id=1, detected=False)  # 3.6 km/h -> band "<7"
    runners = _runner(5.0, range(30), player_id=2)  # 18 km/h -> band "7-25"
    keeper = _runner(1.0, range(30), player_id=3).assign(role="GK")
    out = detection_summary(pd.concat([walkers, runners, keeper], ignore_index=True))
    by = out.set_index("band")
    assert set(by.index) == {"<7", "7-25"}
    assert by.loc["<7", "frames"] == 26 and by.loc["<7", "pct_detected"] == 0.0
    assert by.loc["7-25", "frames"] == 26 and by.loc["7-25", "pct_detected"] == 100.0
