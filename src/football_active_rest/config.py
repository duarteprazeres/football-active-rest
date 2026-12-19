"""Central configuration: paths, dataset constants and the interim table schema.

NOTE (why this file exists): parameters live in one configuration file, never as
magic numbers scattered around. Everything that more than one module needs to
know (which matches exist, which columns the table has, where files live) is
defined here, together with the model parameters (rest threshold of 6 km/h,
minimum duration of 3 s, etc.).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

#: The official matches of the SkillCorner open data (`data/matches.json` of the repository).
#: NOTE: the original plan assumed 10, but the repository now has 20; we use all of them.
MATCH_IDS: tuple[int, ...] = (
    1874553, 1886347, 1899585, 1925299, 1927964, 1953632, 1959846,
    1986691, 1996435, 1996436, 2006229, 2006363, 2007448, 2007721,
    2010085, 2011166, 2013725, 2015213, 2016236, 2017461,
)  # fmt: skip

#: The four files of each match.
MATCH_FILES: tuple[str, ...] = ("match.json", "dynamic_events.csv", "phases_of_play.csv", "tracking_extrapolated.jsonl")

#: Two data batches. A: event positions coincide with the tracking; B: they differ by 0.3-0.7 m on average.
BATCHES: tuple[str, ...] = ("A", "B")
BATCH_B_MATCHES: tuple[int, ...] = (
    1886347, 1899585, 1925299, 1953632, 1996435, 2006229, 2011166, 2013725, 2015213, 2017461,
)  # fmt: skip

#: League aggregate tables (PSV99, HSR, sprints...) used for the physical validation.
AGGREGATE_FILES: tuple[str, ...] = (
    "aus1league_obraggregates_20242025.csv",
    "aus1league_passingaggregates_20242025.csv",
    "aus1league_physicalaggregates_20242025.csv",
)

#: Columns of the interim table (one row per player-frame), in order.
#: NOTE: this is the "contract" between the raw conversion and the preprocessing. If it changes here, the tests flag it.
INTERIM_COLUMNS: tuple[str, ...] = (
    "match_id", "frame", "period", "player_id", "team_id", "team", "role",
    "x", "y", "is_detected", "ball_x", "ball_y", "ball_z", "ball_is_detected",
    "possession_team", "batch",
)  # fmt: skip

# The 18 outfield player roles that exist in the 20 matches (plus GK), grouped into 6 families for the position analysis.
# NOTE (design decisions, confirmed): SkillCorner groups LM/RM under "Midfield" and LF/RF under "Wide Attacker".
#   - LM/RM -> central/attacking midfielder: across the 20 matches the mean |y| is ~12 m, equal to LDM/RDM and far
#     from the wingers (LW/RW ~15.4 m); in practice they play as wide midfielders, not as wingers.
#   - LF/RF -> winger (SkillCorner groups them with the wingers); LWB/RWB -> full-back.
# "SUB" (substitute) never appears in the tracking; GK is left out of the position analyses.
ROLE_TO_POSITION_GROUP: dict[str, str | None] = {
    "CB": "centre_back", "LCB": "centre_back", "RCB": "centre_back",
    "LB": "full_back", "RB": "full_back", "LWB": "full_back", "RWB": "full_back",
    "DM": "defensive_midfielder", "LDM": "defensive_midfielder", "RDM": "defensive_midfielder",
    "AM": "central_midfielder", "LM": "central_midfielder", "RM": "central_midfielder",
    "LW": "winger", "RW": "winger", "LF": "winger", "RF": "winger",
    "CF": "centre_forward",
    "GK": None,
}  # fmt: skip

# kloppy uses its own code for some roles; we translate them to the SkillCorner convention of the package.
# kloppy converts SkillCorner's CF into Striker ("ST"): corrected here.
# KNOWN LIMITATION (not recoverable): kloppy also maps LWB/RWB to LB/RB, so anyone using
# `from_kloppy` with SkillCorner data loses the distinction between full-back and wing-back (19 players in the 20 matches).
# For SkillCorner always use the native reader (io.skillcorner).
KLOPPY_TO_PACKAGE_ROLE: dict[str, str] = {"ST": "CF"}

FRAME_RATE_HZ = 10  # SkillCorner tracking is at 10 frames per second

# --- Parameters of the detection diagnostic (detection.py) ---
# Speed bands in km/h. 25-36 = real sprint; >36 = physically implausible in football (noise/extrapolation).
SPEED_BAND_EDGES_KMH: tuple[float, ...] = (0.0, 7.0, 25.0, 36.0, float("inf"))
SPEED_BAND_LABELS: tuple[str, ...] = ("<7", "7-25", "25-36", ">36")
# Window of the rudimentary speed: frames on each side of the central frame (2 -> 0.4 s at 10 Hz).
SPEED_HALF_WINDOW_FRAMES = 2

# --- Preprocessing parameters (preprocessing, moments, rest) ---
# Segmentation: a tracking gap with more than MAX_GAP_FRAMES missing frames (0.3 s) cuts the trajectory.
# NOTE: in the 20 matches there are 1,300 gaps, all of them camera blackouts affecting the 22 players at once with at
#   least 10 missing frames (1.0 s; only 106 are shorter than 7.5 s). Short gaps (1-3 frames) are interpolated
#   linearly, but they do not exist in the real data.
MAX_GAP_FRAMES = 3
# Savitzky-Golay: window of 11 frames (1.1 s) and polynomial of degree 2, applied to x and y; derivatives come from the filter itself.
SG_WINDOW_FRAMES = 11
SG_POLYORDER = 2
# Physical limits: above these the value is flagged `valid=False` (never clipped or altered).
MAX_SPEED_MS = 10.5
MAX_ACC_MS2 = 8.0
# Confidence: conf = exp(-dt / tau), dt = duration (s) of the undetected period the frame belongs to. 1 if detected.
# NOTE: the original plan used the time since the last detection and tau = 3 s. The calibration (scripts/calibrate_tau.py,
#   20 matches, 1.38 M hidden frames) shows that the error depends on the DURATION of the hidden period (AUC 0.65 against
#   0.58 for "time since the last detection"). The exponential fit gives tau = 8.7 s
#   (conf = 0.5 when the undetected period lasts 6.0 s).
CONF_TAU_S = 8.7
# Rest frames only enter the value model with confidence >= this.
MIN_CONF = 0.5
# Speed bands in km/h: (-inf, 6] rest, (6, 15] jog, (15, 20] run, (20, 25] HSR, > 25 sprint.
REST_SPEED_KMH = 6.0
SPEED_BANDS_KMH: tuple[float, ...] = (float("-inf"), REST_SPEED_KMH, 15.0, 20.0, 25.0, float("inf"))
SPEED_BAND_NAMES: tuple[str, ...] = ("rest", "jog", "run", "hsr", "sprint")
# Rest: speed <= REST_SPEED_KMH for at least MIN_REST_S consecutive seconds (extracted without looking at the moment).
MIN_REST_S = 3.0

# Game moments. `moment` is NA in set pieces, when the ball is out of play and in the chaotic phase that gives no change of possession.
MOMENTS: tuple[str, ...] = ("off_org", "def_org", "off_trans", "def_trans")
# Initial chaotic contest of a change of possession (no effective loss yet): outside the 4 moments and reported separately.
CONTESTED = "contested"
MOMENT_VALUES: tuple[str, ...] = (*MOMENTS, CONTESTED)  # the possible values of the `moment` column
ON_BALL_MOMENTS: tuple[str, ...] = ("off_org", "off_trans")  # the team in these moments is the one with the ball
# Ball state (ball.py): controlled if the carrier is within <= 4 m and the ball at <= 1.5 m height; in flight for at most
# BALL_FLIGHT_MAX_S after the last control by the same team; after that, loose.
BALL_CONTROL_MAX_DIST_M = 4.0
BALL_CONTROL_MAX_Z_M = 1.5
BALL_FLIGHT_MAX_S = 1.5
BALL_STATES: tuple[str, ...] = ("controlled", "in_flight", "loose")
# Two contiguous phases (one right after the other) are at most this many frames apart: it is a change of possession in play.
MAX_PHASE_GAP_FRAMES = 5
MAX_TRANSITION_S = 12.0  # maximum length of a transition
REORG_HOLD_S = 1.0  # the reorganisation has to hold for this long
REORG_NBEHIND_QUANTILE = 0.25  # number of players behind the ball >= this quantile of the team block
REORG_LENGTH_QUANTILE = 0.75  # block length <= this quantile of the team block
# Reorganisation references conditioned on the third of the pitch where the ball is (seen from the defending team).
REORG_THIRD_EDGES_M: tuple[float, float] = (-17.5, 17.5)
REORG_MIN_REF_FRAMES = 300  # with fewer frames in a third, the reference of all thirds is used
BLOCK_PHASES: tuple[str, ...] = ("high_block", "medium_block", "low_block")
SUB_PHASES: tuple[str, ...] = (
    "build_up", "create", "finish", "direct", "quick_break", "transition",
    "high_block", "medium_block", "low_block", "defending_direct", "defending_quick_break", "defending_transition",
    "chaotic", "set_play", "defending_set_play",
)  # fmt: skip

# --- Parameters of the per-player physical profile (player_profile.py) ---
# v_max = high quantile of speed over eligible frames. The P99.5 of ALL frames measures how long the player
# sprints (sprint = 0.5-0.7% of frames), not the speed he can reach: with P99.9 the per-player median (7.9 m/s)
# is at the level of SkillCorner's PSV99 (MAE 0.22 m/s).
PROFILE_VMAX_QUANTILE = 0.999
# a0 = intercept of `a_max(v) = a0 (1 - v / v_max)`, fitted to the PROFILE_ACC_QUANTILE quantile of positive acceleration
# in bands of 1 m/s, with the line ANCHORED at (v_max, 0) (a single free parameter). A free 2-parameter line is
# flattened by the slow bands (walking/stopping) and gives an a0 about a third lower.
PROFILE_ACC_QUANTILE = 0.995
PROFILE_ACC_BANDS_MS: tuple[float, float] = (1.0, 6.0)  # bands [1,2) ... [5,6) m/s; the [0,1) band is left out
PROFILE_MIN_BAND_SAMPLES = 50  # minimum samples of a band to enter the fit
PROFILE_MIN_FRAMES = 3000  # minimum eligible frames (5 min); below this the player uses the position profile
PROFILE_FAST_MS = 5.0  # a "fast" frame has speed >= this; it counts as evidence of capacity
PROFILE_SHRINK_K = 100.0  # weight of the own profile = n_fast / (n_fast + K), the rest goes to the position median
PROFILE_VMAX_FLOOR_QUANTILE = 0.25  # v_max never below this quantile of the position (capacity != habit)
REACTION_TIME_S = 0.25  # reaction time of a stationary player, only for starts from rest

# --- Parameters of the opportunity cost (energy.py, simulate.py, choice.py, opportunity.py) ---
HORIZON_S = 2.0
N_DIRECTIONS = 8  # simplified version: 25 actions (stay + 8 directions x walk, run, sprint)
RUN_FRACTION = 0.6  # run = 60% of the player's own v_max
SIM_DT_S = 0.1
PATH_TIMES_S: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0)  # instants of the passing window along the path
# Energy (di Prampero / Osgnach 2010): equivalent slope ES = a / g, clipped to the measured domain; K_T = grass.
GRAVITY_MS2 = 9.81
ES_LIMIT = 0.45
TERRAIN_KT = 1.29
EC_COEF: tuple[float, ...] = (155.4, -30.4, -43.3, 46.3, 19.5, 3.6)  # degree-5 polynomial in ES (J/kg/m)
# Intensity classes to decide whether there is reaction time (pre-registered rule).
STILL_SPEED_MS = 0.5
WALK_CLASS_SPEED_MS = 2.0
SPRINT_CLASS_FRACTION = 0.75
SAME_DIRECTION_DEG = 22.5
# Decision instants and choice model.
DECISION_STEP_FRAMES = 10  # one per second
CHOICE_STEP_FRAMES = 20  # one every 2 s per player (horizons do not overlap)
CONTEXT_RADIUS_M = 25.0
CONTEXT_CONF_MIN = 0.7
DELTA_QUANTILE = 0.75

# --- Parameters of the space model: controlled space weighted by threat ---
SPACE_HORIZON_S = 3.0  # the minimum duration of a rest
SPACE_CHOICE_STEP_FRAMES = 30  # one choice instant every 3 s per player
CHASE_GAIN_S = 0.5  # time constant with which the marker corrects the position error
MARKER_MAX_DIST_M = 12.0  # the assigned opponent only chases if within this distance or less at t
H5B_SEEN_MATCHES: tuple[int, ...] = (1874553, 1886347)  # seen before the pre-registration: left out of the confirmatory test
SPACE_SEED = 20261204

# --- Parameters of the rest value (geometry.py, passing.py, factors.py, rest_value.py) ---
# Pitch control: cells of PC_CELL_M metres; influence of each player exp(-arrival_time / PC_TAU_S) (t in s).
PC_CELL_M = 2.5
PC_TAU_S = 0.6
# Local pressure on a player: exp(-time_of_nearest_opponent / PRESSURE_TAU_S).
PRESSURE_TAU_S = 1.0
# Ground pass: ball speed, passer preparation time and width (s) of the "intercepted / not" transition.
BALL_SPEED_MS = 15.0
PASS_PREP_S = 0.3
PASS_MARGIN_SIGMA_S = 0.3
LANE_SPACING_M = 2.0  # the passing lane is sampled every 2 m (a fixed number of points would miss defenders on long passes)
LANE_BLOCK_WIDTH_M = 1.0  # width (m) with which a teammate blocks the passing lane to another
# Goalkeepers have no profile (they are outside player_profile): fixed values, they only enter as opponents in the arrival times.
GK_V_MAX_MS = 7.0
GK_A0_MS2 = 5.0
GK_D_MAX_MS2 = 4.3
# Offside: width (m) of the soft gate.
OFFSIDE_GATE_SIGMA_M = 0.5
# A way of resting while defending cannot drop the offside line by more than this relative to the line of the teammates.
LINE_DROP_MARGIN_M = 0.5
# "Last line" (descriptive): at t the player is the second deepest of the teammates, or up to this far ahead of him, or behind.
LINE_PLAYER_MARGIN_M = 1.0
# Pinning (C1): maximum distance (m) at which an assigned opponent counts as pinned.
PIN_MAX_DIST_M = 12.0
# Free space ahead (B2): rays of 5 degrees in the half-plane, maximum reach and sampling step (m); alpha of the angular weight.
RAY_STEP_DEG = 5.0
RAY_MAX_M = 15.0
RAY_ALPHA = 0.0
# Local superiority (B3) and numerical balance (C3): widths of the Gaussian kernels (m).
SUPERIORITY_SIGMA_M = 10.0
SECTOR_LATERAL_SIGMA_M = 10.0
SECTOR_LONGITUDINAL_SIGMA_M = 15.0
# Block spacing (defence C1): distance to the nearest teammate above which there is excess (m).
SPACING_REF_M = 11.0  # P75 of the distance to the nearest teammate in defensive organisation (14,620 player-frames from 3 matches: P50 8.7 m, P75 10.8 m, P95 14.8 m)
# Balance / shifting: time available (s) until the opponent's first progression pass; default P(the ball switches).
T_AVAILABLE_S = 2.0
SWITCH_PROB_DEFAULT = 0.3
# Probability of losing the receiving option, only used when there is no trained model (with a model its mean is used, which
# is stored in the file): the mean of the model fitted on the 20 matches, on the scale of the loss in the next 5 s. The
# earlier value (0.243) was the mean of SkillCorner's `xloss`, which measures something else (possession ending in a loss)
# and gave the balance almost three times the weight.
P_LOSS_DEFAULT = 0.092
# Normalisation: one frame in every REF_SAMPLE_STEP (at 10 fps, 25 = 0.4 fps) forms the reference; z clipped at ±Z_CLIP.
REF_SAMPLE_STEP = 25
Z_CLIP = 3.0
KNOTS_MAX = 2000  # quantiles stored per reference cell (rank error <= 1/KNOTS_MAX)
ZERO_SNAP = 1e-9  # |value| below this is zero (Gaussian tails of 1e-15 must not be ranked as if they were different)
# Suspended factors: computed and reported, but they do not enter the VR. B1 depends on the unvalidated "facing the ball"
# proxy; it comes back (or leaves for good) depending on the body-pose block.
SUSPENDED_FACTORS: tuple[str, ...] = ("atk_B1_open_support",)
SAMPLE_STEP_2FPS = 5  # the rest value is scored at 2 fps

# --- Default pitch (plotting.py), used only when the match.json is not passed ---
DEFAULT_PITCH_LENGTH_M = 104.0
DEFAULT_PITCH_WIDTH_M = 68.0


# WHAT IT DOES: finds the project root folder (the one containing pyproject.toml).
# WHY: so `data/` is always the same folder, whether the code runs from the root or from `notebooks/`.
#      (Fixes the bug where data ended up in notebooks/data/.)
# INPUT -> OUTPUT: nothing -> Path of the project root.
def project_root() -> Path:
    """Project folder: the first one, going up from the current folder, that has `pyproject.toml`.

    NOTE (bug this fixes): with the relative path "." data ended up in
    `notebooks/data/` when a notebook ran from `notebooks/`. This way,
    `data/` is always the same folder, wherever the call comes from.
    """
    here = Path.cwd().resolve()
    for folder in (here, *here.parents):
        if (folder / "pyproject.toml").exists():
            return folder
    return here


# WHAT IT IS: a "map" of the project's data folders (raw -> interim -> processed).
# WHY: nobody writes paths by hand; everybody asks `Paths`. If the structure changes, only this place changes.
#      `root` can be replaced in tests by a temporary folder.
@dataclass(frozen=True)
class Paths:
    """Data layout: raw (downloaded) -> interim (conversion) -> processed (later stages).

    NOTE: `root` is parameterisable so tests can use a temporary
    folder instead of touching the real data.
    """

    root: Path = field(default_factory=project_root)

    # WHAT IT DOES: folder of the downloaded original files (data/raw).
    @property
    def raw(self) -> Path:
        return self.root / "data" / "raw"

    # WHAT IT DOES: folder of the interim Parquet files (data/interim): one player-frame table per match.
    @property
    def interim(self) -> Path:
        return self.root / "data" / "interim"

    # WHAT IT DOES: folder of the outputs of the later stages (data/processed).
    @property
    def processed(self) -> Path:
        return self.root / "data" / "processed"

    # WHAT IT DOES: folder of the original files of ONE match (data/raw/{id}).
    # INPUT -> OUTPUT: match id -> Path.
    def raw_match(self, match_id: int) -> Path:
        return self.raw / str(match_id)

    # WHAT IT DOES: path of the Parquet of ONE match (data/interim/{id}.parquet).
    # INPUT -> OUTPUT: match id -> Path.
    def interim_file(self, match_id: int) -> Path:
        return self.interim / f"{match_id}.parquet"
