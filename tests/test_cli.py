"""Tests of the command line. Only `--dry-run`, fake stages and a fake runner: the real pipeline never runs."""
import io
import os
import subprocess
import sys
import time

import pytest

from football_active_rest import cli
from football_active_rest.cli import STAGES, Stage, main
from football_active_rest.config import MATCH_IDS


def run(argv, registry=None, runner=None):
    out = io.StringIO()
    code = main(argv, registry=registry, runner=runner, out=out)
    return code, out.getvalue()


def touch(path, mtime=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x", encoding="utf-8")
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


# FIXTURE: a fake root with scripts and fake stages (a, b, c) in order; `c` has no script.
@pytest.fixture
def fake(tmp_path):
    (tmp_path / "scripts").mkdir()
    for name in ("a", "b"):
        (tmp_path / "scripts" / f"{name}.py").write_text("", encoding="utf-8")
    registry = (
        Stage("a", "scripts/a.py", "first", inputs=("in/{match}.txt",), outputs=("out/a_{match}.txt",), matches_flag="--matches", partial_ok=True),
        Stage("b", "scripts/b.py", "second", args=("--x", "1"), inputs=("out/a_{match}.txt",), outputs=("out/b.txt",)),
        Stage("c", "scripts/c.py", "missing script", outputs=("out/c.txt",)),
    )
    return tmp_path, registry


# TEST: the real registry points to real scripts in pipeline order, with no repeated names; absent stages do not blow up.
def test_real_registry_is_sane():
    names = [s.name for s in STAGES]
    assert len(names) == len(set(names))
    assert names.index("download") < names.index("convert") < names.index("process") < names.index("rest_value")
    assert all(s.script.startswith("scripts/") and s.script.endswith(".py") for s in STAGES)
    assert set(cli.QUICK_STAGES) <= set(names)
    assert names.index("rest_value") < names.index("opportunity_cost") < names.index("gates") < names.index("phase4") < names.index("phase5a") < names.index("figures")
    assert "process" not in cli.QUICK_STAGES  # it would rewrite the tables of the 20 matches


# TEST: the real registry follows the adopted model (d34): no old script (d27), and all referenced scripts exist in the repository.
def test_real_registry_follows_the_adopted_model():
    root = os.path.join(os.path.dirname(__file__), "..")
    by_name = {s.name: s for s in STAGES}
    assert not any("d27" in s.script for s in STAGES)
    assert by_name["opportunity_cost"].script == "scripts/run_d34.py"
    assert by_name["opportunity_cost"].args[:6] == ("--stages", "prep", "instants", "classify", "h5b", "h5b_tables")
    assert by_name["gates"].script == "scripts/check_d34_gates.py"
    assert by_name["phase4"].args == by_name["phase5a"].args == ("--model", "d34")
    assert by_name["figures"].script == "scripts/make_readme_figures.py"
    for s in STAGES:
        if s.name != "quick_figure":  # the quick-mode script does not exist yet: the stage shows up as «unavailable»
            assert os.path.isfile(os.path.join(root, s.script)), s.script


# TEST: `reproduce --dry-run` over the real registry lists the right stages, in order, without running anything.
def test_real_dry_run_lists_the_adopted_stages():
    def boom(*a, **k):
        raise AssertionError("nothing may run in --dry-run")

    code, text = run(["reproduce", "--dry-run", "--stages", "opportunity_cost", "gates", "phase4", "phase5a", "figures", "--force"], runner=boom)
    assert code == 0
    assert "scripts/run_d34.py --stages prep instants classify h5b h5b_tables --all-matches --resume" in text
    assert "scripts/check_d34_gates.py" in text
    assert "scripts/run_phase4.py --model d34" in text and "scripts/run_phase5a.py --model d34" in text
    assert "scripts/make_readme_figures.py" in text and "run_d27" not in text and "make_figures" not in text


# TEST: dry-run prints the plan and runs nothing (the fake runner would blow up if called).
def test_dry_run_prints_plan_and_runs_nothing(fake):
    root, registry = fake

    def boom(*a, **k):
        raise AssertionError("nothing may run in --dry-run")

    code, text = run(["reproduce", "--dry-run", "--root", str(root)], registry, boom)
    assert code == 0
    lines = text.splitlines()
    assert "[1/3] a" in lines[2] and cli.RUN in lines[2] and "--matches" in lines[2] and str(MATCH_IDS[0]) in lines[2]
    assert "[2/3] b" in lines[3] and "--x 1" in lines[3]
    assert "[3/3] c" in lines[4] and cli.UNAVAILABLE in lines[4]


# TEST: a stage with outputs newer than the inputs is skipped; --force redoes it.
def test_skip_when_up_to_date_and_force(fake):
    root, registry = fake
    now = time.time()
    touch(root / "in" / "1886347.txt", now - 100)
    touch(root / "out" / "a_1886347.txt", now - 10)
    argv = ["reproduce", "--dry-run", "--root", str(root), "--matches", "1886347", "--stages", "a"]
    assert cli.SKIP in run(argv, registry)[1]
    assert cli.RUN in run([*argv, "--force"], registry)[1]
    touch(root / "in" / "1886347.txt", now)  # input newer than the output
    assert cli.RUN in run(argv, registry)[1]


# TEST: a missing output, or a stage without declared outputs, is never skipped.
def test_missing_or_undeclared_outputs_always_run(fake, tmp_path):
    root, registry = fake
    assert not cli.is_up_to_date(registry[0], root, [1886347])
    assert not cli.is_up_to_date(Stage("n", "scripts/a.py", "no outputs"), root, [1886347])


# TEST: with partial matches, the stages that would rewrite tables of the 20 matches are blocked; --allow-partial releases them.
def test_partial_run_blocks_shared_tables(fake):
    root, registry = fake
    argv = ["reproduce", "--root", str(root), "--matches", "1886347"]
    code, text = run([*argv, "--dry-run"], registry)
    assert code == 0 and cli.BLOCKED in text  # `b` accepts only the 20 matches
    calls = []
    code, _ = run(argv, registry, lambda *a, **k: calls.append(a))
    assert code == 2 and calls == []  # refuses before running anything
    plan = cli.build_plan(registry, root, (1886347,), partial=True, allow_partial=True)
    assert [p.status for p in plan[:2]] == [cli.RUN, cli.RUN]


# TEST: --quick without --matches uses the pilot match and only the quick stages, in registry order.
def test_quick_defaults(fake):
    root, _ = fake
    registry = tuple(Stage(n, f"scripts/{n}.py", n, matches_flag="--matches", partial_ok=True) for n in ("download", "process", "convert", "quick_figure"))
    code, text = run(["reproduce", "--dry-run", "--quick", "--root", str(root)], registry)
    assert code == 0 and "matches: 1 (1886347)" in text
    shown = [ln.split()[1] for ln in text.splitlines()[2:]]
    assert shown == ["download", "convert", "quick_figure"]  # `process` left out and registry order


# TEST: usage errors give code 2 and a clear message (stage, match, settings, file).
def test_usage_errors(fake, tmp_path, capsys):
    root, registry = fake
    assert run(["reproduce", "--dry-run", "--root", str(root), "--stages", "zzz"], registry)[0] == 2
    assert "unknown stage" in capsys.readouterr().err
    assert run(["reproduce", "--dry-run", "--root", str(root), "--matches", "1"], registry)[0] == 2
    assert "unknown match" in capsys.readouterr().err
    custom = tmp_path / "s.json"
    custom.write_text('{"rest_speed_kmh": 5.0}', encoding="utf-8")
    assert run(["reproduce", "--dry-run", "--root", str(root), "--settings", str(custom)], registry)[0] == 2
    assert "study's default settings" in capsys.readouterr().err
    assert run(["reproduce", "--dry-run", "--settings", str(tmp_path / "none.json")], registry)[0] == 2
    assert run(["frobnicate"])[0] == 2


# TEST: execution with a fake runner: order, command, cwd, PYTHONPATH=src:scripts; skipped and unavailable stages do not run.
def test_execution_order_env_and_cwd(fake):
    root, registry = fake
    calls = []

    def fake_runner(cmd, cwd, env):
        calls.append((cmd, cwd, env))
        return subprocess.CompletedProcess(cmd, 0)

    code, _ = run(["reproduce", "--root", str(root), "--allow-partial", "--matches", "1886347"], registry, fake_runner)
    assert code == 0 and len(calls) == 2  # `c` unavailable
    (cmd_a, cwd_a, env_a), (cmd_b, _, _) = calls
    assert cmd_a == [sys.executable, "scripts/a.py", "--matches", "1886347"]
    assert cmd_b == [sys.executable, "scripts/b.py", "--x", "1"]
    assert cwd_a == str(root.resolve())
    assert env_a["PYTHONPATH"].split(os.pathsep)[:2] == [str(root.resolve() / "src"), str(root.resolve() / "scripts")]


# TEST: if a stage fails, the run stops and returns 1 (the following ones do not run).
def test_failure_stops_the_run(fake, capsys):
    root, registry = fake
    seen = []

    def failing(cmd, cwd, env):
        seen.append(cmd[1])
        return subprocess.CompletedProcess(cmd, 3)

    code, _ = run(["reproduce", "--root", str(root), "--allow-partial", "--matches", "1886347"], registry, failing)
    assert code == 1 and seen == ["scripts/a.py"]
    assert "failed with exit code 3" in capsys.readouterr().err


# TEST: a fake stage REALLY runs in a subprocess, at the root, with src and scripts on the PYTHONPATH (tiny script, no pipeline).
def test_real_subprocess_with_a_fake_script(tmp_path):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "helper_mod.py").write_text("VALUE = 41\n", encoding="utf-8")
    (tmp_path / "scripts" / "fake_stage.py").write_text(
        "import pathlib, helper_mod\npathlib.Path('result.txt').write_text(str(helper_mod.VALUE + 1))\n", encoding="utf-8"
    )
    registry = (Stage("fake", "scripts/fake_stage.py", "fake", outputs=("result.txt",)),)
    code, _ = run(["reproduce", "--root", str(tmp_path)], registry)
    assert code == 0 and (tmp_path / "result.txt").read_text(encoding="utf-8") == "42"
    code, text = run(["reproduce", "--root", str(tmp_path), "--dry-run"], registry)  # now it is up to date
    assert cli.SKIP in text


# TEST: `version` and `settings show` (including a settings file and the missing-file error).
def test_version_and_settings_show(tmp_path, capsys):
    code, text = run(["version"])
    assert code == 0 and text.startswith("football-active-rest ")
    code, text = run(["settings", "show"])
    assert code == 0 and '"rest_speed_kmh": 6.0' in text and "study defaults: True" in text
    custom = tmp_path / "s.json"
    custom.write_text('{"rest_speed_kmh": 5.5}', encoding="utf-8")
    code, text = run(["settings", "show", "--file", str(custom)])
    assert code == 0 and '"rest_speed_kmh": 5.5' in text and "study defaults: False" in text
    assert run(["settings", "show", "--file", str(tmp_path / "none.json")])[0] == 2


# TEST: the module runs as `python -m football_active_rest` (real shell, only `version`).
def test_python_dash_m_entrypoint():
    src = os.path.join(os.path.dirname(__file__), "..", "src")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([src, os.environ.get("PYTHONPATH", "")])}
    done = subprocess.run([sys.executable, "-m", "football_active_rest", "version"], capture_output=True, text=True, env=env, timeout=60)
    assert done.returncode == 0 and done.stdout.startswith("football-active-rest ")
