"""SYNTHETIC SkillCorner match: lets CI run without downloading ~90 MB per match.

NOTE (the idea): instead of real data, we fabricate a tiny match (2 periods x 200
frames, 3 players per team) where we KNOW the right answer. This way the tests
check the logic (orientation, conversion) with certainty, not with "looks fine".
The home team (id 1) attacks towards -x in the 1st half and +x in the 2nd, as in the real pilot match.
Each team has a goalkeeper (GK), a centre-back (CB) and a striker (CF). In the `finish` phase the team
in possession pushes 20 m forward; in `build_up` it stays back. This reproduces the real pattern
(build_up ≈ -18 m, finish ≈ +20 m) that `check_orientation` looks for.
Usage: the `synthetic_paths` fixture writes the files to a temporary folder.
"""
import json

import pytest

from football_active_rest.config import Paths

MATCH_ID = 999
HOME, AWAY = 1, 2
# (player_id, team_id, role). Player 30 is a substitute who never plays: must not appear in the table.
SQUAD = [(10, HOME, "GK"), (11, HOME, "CB"), (12, HOME, "CF"), (20, AWAY, "GK"), (21, AWAY, "CB"), (22, AWAY, "CF"), (30, AWAY, "SUB")]
N_PER_PERIOD = 200
# SkillCorner role ids (kloppy converts the role from THIS id, not from the acronym)
ROLE_IDS = {"GK": 0, "CB": 2, "CF": 15, "SUB": 17}
BALL_Y = 3.0  # NOTE: != 0 on purpose, so the 180° rotation of the ball (which negates y) is visible in the tests


# NOTE: the ball is only "detected" in 2 of every 3 frames and possession is empty (dead ball) in the last
# frame of each block of 10. This way the tests can tell right values from swapped/constant ones.
def ball_detected(frame: int) -> bool:
    return frame % 3 != 0


# NOTE: variable ball height (0.10 to 2.10 m), including 0.0 (ball on the ground), to catch constants and the "or nan" bug
def ball_z(frame: int) -> float:
    return round(0.1 + (frame % 5) * 0.5, 2) if frame % 7 else 0.0


def dead_ball(i: int) -> bool:
    return i % 10 == 9


BLOCK = 25  # each "phase" lasts 25 frames


# WHAT IT DOES: given the frame number within the period, says which team has possession and which phase it is.
# WHY: generates a predictable pattern (home build_up, home finish, away build_up, away finish, ...) so
#      the tests know exactly what to expect.
def _block(i):
    """Team in possession and phase type at the i-th frame of the period (alternating: home build_up, home finish, away build_up, away finish)."""
    k = i // BLOCK
    return ("home" if k % 4 < 2 else "away"), ("build_up" if k % 2 == 0 else "finish")


# WHAT IT DOES: builds ONE frame of the synthetic match (in the SkillCorner jsonl format) in ORIGINAL coordinates.
# HOW: the GK stays near its own goal; the team in possession pushes 20 m forward in 'finish' and stays back in 'build_up'.
def _frame(frame, period, home_dir, possession, phase, dead=False):
    """Builds a frame in RAW coordinates. `home_dir` = where the home team attacks in the raw frame (+1/-1)."""
    push = {"home": 0.0, "away": 0.0}
    push[possession] = 0.0 if phase == "build_up" else 20.0
    pl = []
    for pid, tid, role in SQUAD[:-1]:
        side = "home" if tid == HOME else "away"
        direction = home_dir if side == "home" else -home_dir
        # the GK stays near its own goal (behind, opposite to the attacking direction)
        if role == "GK":
            x = -direction * 45.0
        elif role == "CB":
            x = direction * (-15.0 + push[side])
        else:
            x = direction * (10.0 + push[side])
        pl.append({"x": x, "y": float(pid % 7), "player_id": pid, "is_detected": pid != 22})  # player 22 is always "extrapolated", to test the flag
    return {
        "frame": frame, "timestamp": f"00:{frame // 600:02d}:{(frame % 600) / 10:05.2f}", "period": period,
        "ball_data": {"x": home_dir * 5.0, "y": BALL_Y, "z": ball_z(frame), "is_detected": ball_detected(frame)},
        "possession": {"player_id": None, "group": None if dead else {"home": "home team", "away": "away team"}[possession]},
        "player_data": pl,
    }  # fmt: skip


# WHAT IT IS: a pytest "fixture": before each test that asks for it, it prepares a complete synthetic match
#             (match.json, tracking and phases) in a temporary folder that is deleted at the end.
# WHY: tests run in seconds without downloading real data.
# OUTPUT: a Paths object pointing to that temporary folder.
@pytest.fixture
def synthetic_paths(tmp_path):
    paths = Paths(root=tmp_path)
    raw = paths.raw_match(MATCH_ID)
    raw.mkdir(parents=True)
    # extra fields (trackable_object, number, names, start_time, ...) are the ones the kloppy parser requires
    players = [
        {
            "id": pid, "team_id": tid, "trackable_object": 1000 + pid, "number": pid, "first_name": "P",
            "last_name": str(pid), "start_time": "00:00:00", "player_role": {"id": ROLE_IDS[role], "acronym": role},
        }
        for pid, tid, role in SQUAD
    ]  # fmt: skip
    meta = {
        "id": MATCH_ID, "home_team": {"id": HOME, "name": "Home", "short_name": "H"},
        "away_team": {"id": AWAY, "name": "Away", "short_name": "A"},
        "home_team_side": ["right_to_left", "left_to_right"],
        "pitch_length": 104, "pitch_width": 68, "players": players, "referees": [], "ball": {"trackable_object": 55},
        "home_team_score": 1, "away_team_score": 0, "date_time": "2024-11-30T04:00:00Z",
    }  # fmt: skip
    (raw / f"{MATCH_ID}_match.json").write_text(json.dumps(meta))
    # 5 empty initial frames (no period or players), as before the whistle in the real file: they must be dropped
    lines = [json.dumps({"frame": f, "period": None, "player_data": [], "ball_data": {}, "possession": {}}) for f in range(5)]
    for period, home_dir, start in ((1, -1, 10), (2, 1, 1000)):
        for i in range(N_PER_PERIOD):
            lines.append(json.dumps(_frame(start + i, period, home_dir, *_block(i), dead=dead_ball(i))))
    (raw / f"{MATCH_ID}_tracking_extrapolated.jsonl").write_text("\n".join(lines))
    # game phases consistent with the frames above (same blocks of 25 frames)
    rows = ["period,team_in_possession_id,attacking_side,frame_start,frame_end,team_in_possession_phase_type,team_out_of_possession_phase_type"]
    for period, home_dir, start in ((1, -1, 10), (2, 1, 1000)):
        for k in range(N_PER_PERIOD // BLOCK):
            team, phase = _block(k * BLOCK)
            tid = HOME if team == "home" else AWAY
            team_dir = home_dir if team == "home" else -home_dir
            side = "left_to_right" if team_dir == 1 else "right_to_left"
            rows.append(f"{period},{tid},{side},{start + k * BLOCK},{start + (k + 1) * BLOCK},{phase},medium_block")
    (raw / f"{MATCH_ID}_phases_of_play.csv").write_text("\n".join(rows) + "\n")
    return paths
