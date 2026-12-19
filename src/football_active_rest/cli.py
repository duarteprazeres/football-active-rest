"""Command line: `python -m football_active_rest reproduce | version | settings show`.

NOTE (what `reproduce` does): runs the study stages in order, each one a script in `scripts/` executed in a
subprocess with `PYTHONPATH=src:scripts`. Each stage is skipped if its outputs exist and are newer than its
inputs (`--force` redoes everything). Stages whose script does not exist yet show up as "unavailable" and do not block the others.
`--dry-run` only prints the plan: it is what the tests use; it never runs the real pipeline.

Safety of the results: with a partial `--matches`, the stages that rewrite shared tables of the 20 matches
(`data/processed/*`) are "blocked" and the run refuses to start, unless `--allow-partial` is passed.
Compatible with Python 3.10 (only argparse and the standard library).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from football_active_rest.config import MATCH_IDS
from football_active_rest.settings import Settings, resolve_root

EXIT_OK, EXIT_FAILED, EXIT_USAGE = 0, 1, 2

# States of a stage in the plan (text the user sees: English).
RUN, SKIP, UNAVAILABLE, BLOCKED = "run", "skip (up to date)", "unavailable (script missing)", "blocked (partial run)"


# WHAT IT IS: a stage of `reproduce`. `inputs`/`outputs` are paths relative to the root; `{match}` expands per match.
#   `args` always apply; `matches_flag` is the argument that receives the match ids (empty = the stage does not accept them);
#   `partial_ok` says whether the stage can run with a subset of matches without spoiling tables of the 20 matches;
#   `partial_args` are added in partial runs (e.g. write the summary somewhere else).
@dataclass(frozen=True)
class Stage:
    name: str
    script: str
    description: str
    args: tuple[str, ...] = ()
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    matches_flag: str = ""
    partial_ok: bool = False
    partial_args: tuple[str, ...] = ()


# Registry of the stages, in pipeline order (download, conversion, preprocessing, physical profile, pass and loss models, VR, opportunity cost,
# gates, position/profile/style analysis, validation, figures), all with the adopted model. The outputs of `phase4`/`phase5a` are the reports; `pose` does not declare an output yet (it always runs).
STAGES: tuple[Stage, ...] = (
    Stage("download", "scripts/download_data.py", "download of the raw SkillCorner files",
          outputs=("data/raw/{match}/{match}_tracking_extrapolated.jsonl", "data/raw/{match}/{match}_match.json"),
          matches_flag="--matches", partial_ok=True),
    Stage("manifest", "scripts/build_manifest.py", "SHA-256 manifest of the raw files",
          inputs=("data/raw/{match}/{match}_tracking_extrapolated.jsonl",), outputs=("data/raw/MANIFEST.json",), partial_ok=False),
    Stage("convert", "scripts/convert_data.py", "raw -> interim parquet (one per match)",
          args=("--skip-existing",),
          inputs=("data/raw/{match}/{match}_tracking_extrapolated.jsonl", "data/raw/{match}/{match}_match.json"),
          outputs=("data/interim/{match}.parquet",), matches_flag="--matches", partial_ok=True,
          partial_args=("--detection-out", "data/interim/detection_by_match_partial.csv")),
    Stage("process", "scripts/process_data.py", "Phase 1: kinematics, moments and rest periods",
          inputs=("data/interim/{match}.parquet",),
          outputs=("data/processed/frames.parquet", "data/processed/rest_periods.parquet", "data/processed/moments.parquet"),
          matches_flag="--matches"),
    Stage("profile", "scripts/build_player_profile.py", "physical profile per player",
          inputs=("data/processed/frames.parquet",), outputs=("data/processed/player_profile.parquet",)),
    Stage("pass_model", "scripts/fit_pass_model.py", "xT surface and pass model",
          inputs=("data/processed/frames.parquet",), outputs=("data/processed/pass_model.json", "data/processed/xt_surface.npy")),
    Stage("loss_model", "scripts/fit_loss_model.py", "possession-loss model",
          inputs=("data/processed/frames.parquet",), outputs=("data/processed/loss_model.json",)),
    Stage("rest_value", "scripts/compute_rest_value.py", "Phase 2: rest value (VR)",
          inputs=("data/processed/rest_periods.parquet", "data/processed/player_profile.parquet", "data/processed/pass_model.json",
                  "data/processed/loss_model.json"),
          outputs=("data/processed/rest_value.parquet", "data/processed/factor_reference.parquet"), matches_flag="--matches"),
    Stage("opportunity_cost", "scripts/run_d34.py", "Phase 3b: opportunity cost with causal replanning (adopted space model)",
          args=("--stages", "prep", "instants", "classify", "h5b", "h5b_tables", "--all-matches", "--resume"),
          inputs=("data/processed/rest_value.parquet",), outputs=("data/processed/d34/prep.json", "data/processed/d34/rests.parquet")),
    Stage("gates", "scripts/check_d34_gates.py", "validation gates of the adopted model against the baseline run (needs data/processed/d27/)",
          inputs=("data/processed/d34/rests.parquet",), outputs=("docs/results/phase3b_d34_gates.md",)),
    Stage("phase4", "scripts/run_phase4.py", "Phase 4: rest by position x moment, player profile, team style",
          args=("--model", "d34"),
          inputs=("data/processed/d34/rests.parquet",), outputs=("docs/results/phase4_profile_d34.md",)),
    Stage("phase5a", "scripts/run_phase5a.py", "Phase 5, block A: validation against the league aggregates",
          args=("--model", "d34"),
          inputs=("data/processed/d34/rests.parquet",), outputs=("docs/results/phase5_h1_blockA_d34.md",)),
    Stage("pose", "scripts/run_pose.py", "Phase 5, block P: 3D pose in two matches"),
    Stage("figures", "scripts/make_readme_figures.py", "README figures",
          inputs=("docs/results/phase4_profile_d34.md",), outputs=("docs/figures/fig1_method.png", "docs/figures/fig2_result.png")),
    Stage("quick_figure", "scripts/quick_figure.py", "figure of one expensive rest (quick mode)",
          inputs=("data/interim/{match}.parquet",), outputs=("figures/quick_expensive_rest.png",), matches_flag="--matches", partial_ok=True),
)  # fmt: skip

QUICK_MATCH = 1886347  # the pilot match; it is the one `--quick` uses without `--matches`
# Stages of `--quick` (one match, without recomputing what is heavy). It does not include `process`: it would rewrite the tables of the 20 matches;
# the quick figure works on the interim table of one match, in memory.
QUICK_STAGES: tuple[str, ...] = ("download", "convert", "quick_figure")


# WHAT IT DOES: replaces `{match}` in each path, one per match.
def _expand(patterns: Sequence[str], matches: Sequence[int]) -> list[str]:
    out: list[str] = []
    for pattern in patterns:
        out.extend([pattern.format(match=m) for m in matches] if "{match}" in pattern else [pattern])
    return out


# WHAT IT DOES: True if there are outputs, they all exist and the oldest is not older than the newest input (that exists).
def is_up_to_date(stage: Stage, root: Path, matches: Sequence[int]) -> bool:
    outs = [root / p for p in _expand(stage.outputs, matches)]
    if not outs or not all(p.exists() for p in outs):
        return False
    ins = [root / p for p in _expand(stage.inputs, matches) if (root / p).exists()]
    if not ins:
        return True
    return min(p.stat().st_mtime for p in outs) >= max(p.stat().st_mtime for p in ins)


@dataclass(frozen=True)
class PlanItem:
    stage: Stage
    status: str
    command: tuple[str, ...]  # without the interpreter; empty if the stage does not run


# WHAT IT DOES: builds the plan: status and command of each requested stage.
# INPUT -> OUTPUT: stages, root, matches, options -> list of `PlanItem` in the order of the stages.
def build_plan(
    stages: Sequence[Stage], root: Path, matches: Sequence[int], force: bool = False, partial: bool = False, allow_partial: bool = False
) -> list[PlanItem]:
    plan: list[PlanItem] = []
    for st in stages:
        cmd = [st.script, *st.args]
        if st.matches_flag:
            cmd += [st.matches_flag, *(str(m) for m in matches)]
        if partial:
            cmd += list(st.partial_args)
        if not (root / st.script).is_file():
            plan.append(PlanItem(st, UNAVAILABLE, ()))
        elif partial and not st.partial_ok and not allow_partial:
            plan.append(PlanItem(st, BLOCKED, ()))
        elif not force and is_up_to_date(st, root, matches):
            plan.append(PlanItem(st, SKIP, ()))
        else:
            plan.append(PlanItem(st, RUN, tuple(cmd)))
    return plan


def _format_plan(plan: Sequence[PlanItem], matches: Sequence[int], root: Path) -> str:
    lines = [f"root: {root}", f"matches: {len(matches)} ({', '.join(str(m) for m in matches[:3])}{', ...' if len(matches) > 3 else ''})"]
    for i, item in enumerate(plan, 1):
        shown = f"  {' '.join(item.command)}" if item.command else ""
        lines.append(f"[{i}/{len(plan)}] {item.stage.name:<17} {item.status}{shown}")
    return "\n".join(lines)


# WHAT IT DOES: the subprocess environment: PYTHONPATH=src:scripts (absolute), leaving the rest untouched.
def _subprocess_env(root: Path) -> dict[str, str]:
    env = dict(os.environ)
    parts = [str(root / "src"), str(root / "scripts")]
    if env.get("PYTHONPATH"):
        parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


Runner = Callable[..., "subprocess.CompletedProcess"]


def _select_stages(registry: Sequence[Stage], names: Sequence[str] | None, quick: bool) -> list[Stage]:
    by_name = {s.name: s for s in registry}
    if names:
        unknown = [n for n in names if n not in by_name]
        if unknown:
            raise ValueError(f"unknown stage(s): {unknown}; available: {[s.name for s in registry]}")
        wanted = set(names)
    elif quick:
        wanted = {n for n in QUICK_STAGES if n in by_name}
    else:
        wanted = set(by_name)
    return [s for s in registry if s.name in wanted]  # always in registry order


def _cmd_reproduce(args: argparse.Namespace, registry: Sequence[Stage], runner: Runner, out) -> int:
    try:
        settings = Settings.load(args.settings) if args.settings else Settings()
        root = Path(args.root).resolve() if args.root else resolve_root()
        stages = _select_stages(registry, args.stages, args.quick)
    except (ValueError, TypeError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if not settings.is_study_default():
        print("error: the scripts still read config.py; only the study's default settings can be reproduced "
              "(see `settings show`).", file=sys.stderr)
        return EXIT_USAGE
    matches = tuple(args.matches) if args.matches else ((QUICK_MATCH,) if args.quick else tuple(MATCH_IDS))
    unknown_matches = sorted(set(matches) - set(MATCH_IDS))
    if unknown_matches:
        print(f"error: unknown match id(s) {unknown_matches}; valid ids are the {len(MATCH_IDS)} in config.MATCH_IDS", file=sys.stderr)
        return EXIT_USAGE
    partial = set(matches) != set(MATCH_IDS)
    plan = build_plan(stages, root, matches, args.force, partial, args.allow_partial)
    print(_format_plan(plan, matches, root), file=out)
    if args.dry_run:
        return EXIT_OK
    blocked = [p.stage.name for p in plan if p.status == BLOCKED]
    if blocked:
        print(f"error: partial run would overwrite shared tables in stage(s) {blocked}; "
              "run them with all matches or pass --allow-partial", file=sys.stderr)
        return EXIT_USAGE
    env = _subprocess_env(root)
    for i, item in enumerate(plan, 1):
        if item.status != RUN:
            continue
        print(f"[{i}/{len(plan)}] {item.stage.name}: {' '.join(item.command)}", file=out, flush=True)
        done = runner([sys.executable, *item.command], cwd=str(root), env=env)
        if done.returncode != 0:
            print(f"error: stage {item.stage.name!r} failed with exit code {done.returncode}; "
                  "later stages were not run (fix it and re-run: finished stages are skipped)", file=sys.stderr)
            return EXIT_FAILED
    return EXIT_OK


def _cmd_version(out) -> int:
    try:
        from football_active_rest import __version__ as version
    except ImportError:  # pragma: no cover - the package is always present when this runs
        version = "unknown"
    print(f"football-active-rest {version}", file=out)
    return EXIT_OK


def _cmd_settings(args: argparse.Namespace, out) -> int:
    try:
        settings = Settings.load(args.file) if args.file else Settings()
        root = settings.resolved_root()
    except (ValueError, TypeError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    out.write(settings.to_json())
    print(f"# fingerprint: {settings.fingerprint()}  study defaults: {settings.is_study_default()}  resolved root: {root}", file=out)
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="football_active_rest", description="Rest as a tactical decision: reproduce the study.")
    sub = parser.add_subparsers(dest="command", required=True)
    rep = sub.add_parser("reproduce", help="run the pipeline stages in order (skips up-to-date ones)")
    rep.add_argument("--matches", type=int, nargs="*", default=None, help="match ids (default: the 20 matches)")
    rep.add_argument("--quick", action="store_true", help="the short path for one match (default 1886347; see QUICK_STAGES)")
    rep.add_argument("--force", action="store_true", help="redo stages even if their outputs are up to date")
    rep.add_argument("--stages", nargs="*", default=None, help="only these stages, by name")
    rep.add_argument("--dry-run", action="store_true", help="print the plan and run nothing")
    rep.add_argument("--allow-partial", action="store_true", help="let a partial --matches run overwrite shared tables")
    rep.add_argument("--root", default=None, help="project root (default: FAR_ROOT, then pyproject.toml search, then cwd)")
    rep.add_argument("--settings", default=None, help="settings JSON (only the study defaults are reproducible for now)")
    sub.add_parser("version", help="print the package version")
    st = sub.add_parser("settings", help="inspect the method settings")
    st_sub = st.add_subparsers(dest="settings_command", required=True)
    show = st_sub.add_parser("show", help="print the settings as JSON")
    show.add_argument("--file", default=None, help="settings JSON to load (default: the study defaults)")
    return parser


# WHAT IT DOES: entry point. `registry` and `runner` exist for the tests (fake stages, no real pipeline).
# INPUT -> OUTPUT: arguments (without the program name) -> exit code (0 ok, 1 stage failed, 2 usage/settings).
def main(argv: Sequence[str] | None = None, registry: Sequence[Stage] | None = None, runner: Runner | None = None, out=None) -> int:
    out = sys.stdout if out is None else out
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as exc:  # argparse exits with 2 on error and 0 on --help
        return int(exc.code or 0)
    if args.command == "version":
        return _cmd_version(out)
    if args.command == "settings":
        return _cmd_settings(args, out)
    return _cmd_reproduce(args, STAGES if registry is None else registry, runner or subprocess.run, out)


if __name__ == "__main__":
    raise SystemExit(main())
