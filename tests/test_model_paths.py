"""`--model {d27,d34}` of run_phase4 and run_phase5a: path selection. Synthetic, no real data."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import model_paths as mp  # noqa: E402
import run_phase4 as p4  # noqa: E402
import run_phase5a as p5  # noqa: E402

P = Path("/data/processed")


def test_d27_keeps_the_legacy_paths():
    assert mp.input_dir(P, "d27") == P / "d27"
    assert mp.output_dir(P, "phase4", "d27") == P / "phase4"
    assert mp.output_dir(P, "phase5", "d27") == P / "phase5"
    assert mp.table_path(P, "phase4", "d27", "exposure.parquet") == P / "exposure.parquet"
    assert mp.report_path(Path("/r"), "phase4_profile", "d27") == Path("/r/docs/results/phase4_profile.md")


def test_d34_never_points_at_a_d27_artefact():
    assert mp.input_dir(P, "d34") == P / "d34"
    assert mp.output_dir(P, "phase4", "d34") == P / "phase4_d34"
    assert mp.output_dir(P, "phase5", "d34") == P / "phase5_d34"
    for name in ("exposure.parquet", "rest_profile.parquet", "player_rest_profile.parquet", "team_rest_profile.parquet"):
        assert mp.table_path(P, "phase4", "d34", name) == P / "phase4_d34" / name
    assert mp.report_path(Path("/r"), "phase4_profile", "d34") == Path("/r/docs/results/phase4_profile_d34.md")
    assert mp.report_path(Path("/r"), "phase5_h1_blockA", "d34") == Path("/r/docs/results/phase5_h1_blockA_d34.md")


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError):
        mp.check_model("d99")


def test_display_matches_the_legacy_text_for_d27():
    assert mp.display(P, mp.table_path(P, "phase4", "d27", "player_rest_profile.parquet")) == "data/processed/player_rest_profile.parquet"
    assert mp.display(P, mp.table_path(P, "phase4", "d34", "player_rest_profile.parquet")) == "data/processed/phase4_d34/player_rest_profile.parquet"


@pytest.fixture
def tree(tmp_path):
    processed = tmp_path / "processed"
    for folder, tag in {"d27": "A", "d34": "B"}.items():
        (processed / folder).mkdir(parents=True)
        pd.DataFrame({"match_id": [1], "player_id": [1], "rest_start": [0], "class": [tag], "inconclusive": [False], "team": ["x"], "moment_onset": ["off_org"]}).to_parquet(processed / folder / "rests.parquet")
    pd.DataFrame({"match_id": [1], "player_id": [1], "start": [0], "end": [40], "n_frames": [40], "position_group": ["centre_back"], "batch": ["A"], "frac_on_ball": [0.0]}).to_parquet(processed / "rest_periods.parquet")
    pd.DataFrame({"match_id": [1], "player_id": [1], "rest_start": [0], "class": ["old"]}).to_parquet(processed / "opportunity_cost_3b.parquet")
    yield SimpleNamespace(processed=processed, root=tmp_path)
    p4.MODEL = p5.MODEL = "d27"


@pytest.mark.parametrize("model, expected", [("d27", "A"), ("d34", "B")])
def test_phase4_population_reads_the_rests_of_the_chosen_model(tree, model, expected):
    p4.MODEL = model
    pop = p4.load_population(tree)
    assert pop["class_d27"].tolist() == [expected]
    assert pop["class_d22"].tolist() == ["old"]  # the d22 variant always comes from the old pipeline, whatever the model


def test_phase4_d34_without_classify_stops_with_a_clear_message(tree):
    (tree.processed / "d34" / "rests.parquet").unlink()
    p4.MODEL = "d34"
    with pytest.raises(SystemExit, match="classify"):
        p4.load_population(tree)


def test_phase4_d34_writes_only_to_its_own_folder(tree):
    p4.MODEL = "d34"
    assert p4.p4dir(tree) == tree.processed / "phase4_d34" and p4.p4dir(tree).is_dir()
    assert p4.table_path(tree, "exposure.parquet") == tree.processed / "phase4_d34" / "exposure.parquet"
    assert not (tree.processed / "phase4").exists()
    p4.MODEL = "d27"
    assert p4.table_path(tree, "exposure.parquet") == tree.processed / "exposure.parquet"


def test_phase5a_out_dir_by_model(tree):
    p5.MODEL = "d34"
    assert p5.out_dir(tree) == tree.processed / "phase5_d34"
    p5.MODEL = "d27"
    assert p5.out_dir(tree) == tree.processed / "phase5"
