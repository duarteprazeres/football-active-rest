"""Capability matrix: what the package can do with tracking from each kloppy provider.

NOTE (why it exists): the promise "works with any tracking" is only true if it is tested and stated
honestly. Two layers:
  1. `PROVIDER_PROFILES`: what is known about each provider (only what was verified in the kloppy 3.19 code; the rest
     stays `None` = "depends on the file: use `capabilities(dataset)`").
  2. `capabilities(dataset)`: inspects a REAL kloppy dataset (possession, ball height, roles, frame rate) and says,
     feature by feature, "yes" / "partial" / "planned" / "no", with the reason.
It only reads `config.py`; it imports `moments` only (and only when inspecting) to see whether `compute_moments_from_possession` already exists.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any

from football_active_rest.config import FRAME_RATE_HZ, KLOPPY_TO_PACKAGE_ROLE, ROLE_TO_POSITION_GROUP

YES, PARTIAL, PLANNED, NO = "yes", "partial", "planned", "no"
LEVELS = (YES, PARTIAL, PLANNED, NO)

#: Features assessed, in the order of the capability table.
FEATURES: tuple[str, ...] = (
    "speed_and_rest", "confidence", "position_groups", "moments", "vr_and_co", "refit_models", "skillcorner_events",
)  # fmt: skip

#: Role limitation of kloppy with SkillCorner (see `config.KLOPPY_TO_PACKAGE_ROLE`): not recoverable through kloppy.
LWB_RWB_LIMITATION = (
    "kloppy maps LWB/RWB to LB/RB: the full-back vs wing-back distinction is lost (19 players in the 20 matches); "
    "use the native reader (io.skillcorner) for SkillCorner data"
)

#: Role codes that kloppy gives when it does not know the position.
_UNKNOWN_ROLE_CODES = (None, "UNK")
# Minimum share of sampled frames with possession to say the dataset HAS possession per frame.
_MIN_POSSESSION_SHARE = 0.10
# Maximum number of inspected frames (evenly spaced): enough to decide, without walking through 100,000 frames.
_MAX_SAMPLED_FRAMES = 2000


# WHAT IT IS: what is known about a provider, without looking at data. `None` = not verified.
@dataclass(frozen=True)
class ProviderProfile:
    name: str  # name of the `kloppy.domain.Provider`
    native_reader: bool  # the package has its own reader (SkillCorner)
    possession: bool | None  # the kloppy serializer fills `ball_owning_team`
    roles: bool | None  # kloppy carries the position of each player
    note: str = ""


PROVIDER_PROFILES: dict[str, ProviderProfile] = {
    p.name: p
    for p in (
        ProviderProfile("SKILLCORNER", True, True, True, LWB_RWB_LIMITATION),
        ProviderProfile("METRICA", False, False, False, "the open sample data has no possession flag and roles are Unknown; 25 Hz"),
        ProviderProfile("STATSPERFORM", False, False, None, "the tracking serializer sets the ball state but not the possession team"),
        ProviderProfile("SECONDSPECTRUM", False, True, None, "possession and ball state are set by the serializer"),
        ProviderProfile("PFF", False, True, None, "possession and ball state are set by the serializer"),
        ProviderProfile("SIGNALITY", False, None, None, "dataset flags are not declared: check with capabilities(dataset)"),
        ProviderProfile("TRACAB", False, None, None, "not verified: check with capabilities(dataset)"),
    )
}  # fmt: skip


# WHAT IT IS: the verdict on a feature: level and short reason.
@dataclass(frozen=True)
class Capability:
    level: str
    note: str = ""


# WHAT IT IS: the result of inspecting a dataset. `features` has one entry per name in `FEATURES`.
@dataclass(frozen=True)
class Capabilities:
    provider: str
    frame_rate_hz: float | None
    n_frames: int
    has_possession: bool
    has_ball_z: bool
    has_detection_flag: bool  # always False via kloppy: the extrapolation flag does not reach kloppy
    needs_resampling: bool  # frame rate different from FRAME_RATE_HZ: the pipeline assumes 10 Hz
    roles: dict[str, str] = field(default_factory=dict)  # player -> kloppy role code
    unmapped_roles: tuple[str, ...] = ()  # codes that `ROLE_TO_POSITION_GROUP` does not know
    features: dict[str, Capability] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()

    def level(self, feature: str) -> str:
        return self.features[feature].level

    def summary(self) -> str:
        lines = [f"provider={self.provider} frame_rate={self.frame_rate_hz} frames={self.n_frames}"]
        lines += [f"  {name:<19} {cap.level:<8} {cap.note}" for name, cap in self.features.items()]
        lines += [f"  ! {w}" for w in self.warnings]
        return "\n".join(lines)


def _provider_name(dataset: Any) -> str:
    provider = getattr(dataset.metadata, "provider", None)
    return str(getattr(provider, "name", provider) or "OTHER")


def _sample(records: list) -> list:
    step = max(1, len(records) // _MAX_SAMPLED_FRAMES)
    return records[::step]


def _role_code(player: Any) -> str | None:
    code = getattr(getattr(player, "starting_position", None), "code", None)
    return KLOPPY_TO_PACKAGE_ROLE.get(code, code) if code is not None else None


def _moments_from_possession_exists() -> bool:
    # the function is `moments.compute_moments_from_possession`; as long as it does not exist the feature is "planned"
    try:
        return hasattr(importlib.import_module("football_active_rest.moments"), "compute_moments_from_possession")
    except ImportError:  # pragma: no cover - environment without the computation dependencies
        return False


# WHAT IT DOES: inspects a kloppy dataset (from any provider) and says what the package can do with it.
# HOW: reads the metadata and a sample of up to 2000 evenly spaced frames (possession, ball height, players with data).
# WHY: the capability table "Tracking only / + possession / + phases and events" has to be true for THIS file, not
#   for the provider in the abstract (the same provider can come with or without possession).
# INPUT -> OUTPUT: kloppy `TrackingDataset` -> `Capabilities`. Clear error if the dataset has no frames.
def capabilities(dataset: Any) -> Capabilities:
    records = list(getattr(dataset, "records", []) or [])
    if not records:
        raise ValueError("kloppy dataset has no frames: nothing to inspect")
    sampled = _sample(records)
    with_possession = sum(1 for fr in sampled if getattr(fr, "ball_owning_team", None) is not None)
    has_possession = with_possession / len(sampled) >= _MIN_POSSESSION_SHARE
    has_ball_z = any(getattr(getattr(fr, "ball_coordinates", None), "z", None) is not None for fr in sampled)

    roles: dict[str, str] = {}
    for fr in sampled:
        for player in fr.players_data:
            roles.setdefault(str(player.player_id), _role_code(player) or "UNK")
    codes = set(roles.values())
    unmapped = tuple(sorted(c for c in codes if c not in ROLE_TO_POSITION_GROUP))
    outfield = [c for c in roles.values() if c != "GK"]
    known = [c for c in outfield if c in ROLE_TO_POSITION_GROUP]

    rate = getattr(dataset.metadata, "frame_rate", None)
    rate = float(rate) if rate else None
    needs_resampling = rate is not None and abs(rate - FRAME_RATE_HZ) > 1e-6
    provider = _provider_name(dataset)
    warnings: list[str] = []

    if rate is None:
        warnings.append("frame rate unknown: the pipeline assumes 10 Hz")
    elif needs_resampling:
        warnings.append(f"frame rate is {rate:g} Hz and the pipeline assumes {FRAME_RATE_HZ} Hz: resample to 10 Hz before add_kinematics")
    if provider == "SKILLCORNER":
        warnings.append(LWB_RWB_LIMITATION)
    if unmapped:
        warnings.append(f"roles without a position group: {list(unmapped)} (add_position_group raises on them)")

    feats: dict[str, Capability] = {}
    feats["speed_and_rest"] = Capability(
        PARTIAL if needs_resampling or rate is None else YES,
        "needs resampling to 10 Hz" if needs_resampling else ("frame rate unknown" if rate is None else "speed <= 6 km/h for >= 3 s"),
    )
    feats["confidence"] = Capability(PARTIAL, "conf = 1 for every frame: kloppy has no extrapolation flag (is_detected is empty)")
    if not outfield or not known:
        feats["position_groups"] = Capability(NO, "no known roles: assign roles before extract_rest_periods (it drops players without a group)")
    elif len(known) < len(outfield):
        feats["position_groups"] = Capability(PARTIAL, f"{len(outfield) - len(known)} of {len(outfield)} outfield players with unmapped roles")
    else:
        feats["position_groups"] = Capability(YES, "all outfield roles map to the 6 position groups")
    if not has_possession:
        feats["moments"] = Capability(NO, "no possession per frame")
    elif _moments_from_possession_exists():
        feats["moments"] = Capability(PARTIAL, "simple version: organisation from possession; transitions from the possession change")
    else:
        feats["moments"] = Capability(PLANNED, "possession is available; moments.compute_moments_from_possession is not implemented yet")
    if feats["moments"].level == NO or feats["position_groups"].level != YES:
        feats["vr_and_co"] = Capability(NO, "needs moments (possession per frame) and known position groups")
    else:
        feats["vr_and_co"] = Capability(feats["moments"].level, "with the shipped models, once moments exist")
    feats["refit_models"] = Capability(NO, "pass, loss and xT models need the SkillCorner phases and events")
    feats["skillcorner_events"] = Capability(NO, "a kloppy tracking dataset carries no SkillCorner phases or events")
    return Capabilities(
        provider=provider, frame_rate_hz=rate, n_frames=len(records), has_possession=has_possession, has_ball_z=has_ball_z,
        has_detection_flag=False, needs_resampling=needs_resampling, roles=roles, unmapped_roles=unmapped, features=feats,
        warnings=tuple(warnings),
    )  # fmt: skip


# WHAT IT DOES: table (list of dictionaries) with what is known about each provider, for the README and the tests.
def provider_matrix() -> list[dict[str, Any]]:
    def mark(value: bool | None) -> str:
        return "unknown" if value is None else ("yes" if value else "no")

    return [
        {"provider": p.name, "native_reader": mark(p.native_reader), "possession": mark(p.possession), "roles": mark(p.roles), "note": p.note}
        for p in PROVIDER_PROFILES.values()
    ]
