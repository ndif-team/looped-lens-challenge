"""The runner on toy datasets: these tests are about how a method is started and what is
reported, not about the benchmark."""

import json
import os
import re
import sys
from pathlib import Path

import pytest

import runner


def dataset(tmp_path: Path, name: str) -> runner.Dataset:
    inputs = tmp_path / "inputs" / name
    inputs.mkdir(parents=True)
    (inputs / "plan.jsonl").write_text("{}\n")
    return runner.Dataset(name, inputs, {"MODEL_ID": "some/model"})


@pytest.fixture
def one(tmp_path) -> list[runner.Dataset]:
    return [dataset(tmp_path, "first")]


@pytest.fixture
def two(tmp_path) -> list[runner.Dataset]:
    return [dataset(tmp_path, "first"), dataset(tmp_path, "second")]


def function_entry(submission: Path, entry: str) -> Path:
    """A submission whose entry is a submission.yaml, beside a module with two lens functions."""
    submission.mkdir(exist_ok=True)
    (submission / "submission.yaml").write_text(entry)
    (submission / "lenses.py").write_text("LAYERS = [12]\n\n\ndef logit_lens(model, h, block_states, layer): ...\n\n\ndef fetch(): ...\n")
    return submission


def test_runs_once_per_dataset_and_collects_outputs(tmp_path, two, standin):
    source = "import os\nopen(os.environ['OUTPUT_DIR'] + '/out.txt', 'w').write(os.environ['DATASET_NAME'])\nprint('ran', os.environ['DATASET_NAME'])\n"
    events = []
    report = runner.run_submission(standin(tmp_path / "s", source), two, tmp_path / "out", echo=False, on_progress=events.append)

    assert report.ok and [r.name for r in report.datasets] == ["first", "second"]
    assert (tmp_path / "out/second/out.txt").read_text() == "second"
    assert "ran first" in (tmp_path / "out/first.log").read_text()
    assert [(e["dataset"], e["state"]) for e in events] == [("first", "running"), ("first", "done"), ("second", "running"), ("second", "done")]


def test_method_sees_the_contract_variables_and_not_internal_ones(tmp_path, one, monkeypatch, standin):
    monkeypatch.setenv("LEADERBOARD_LINKS_URL", "https://example.invalid/secret")
    source = "import json, os\nopen(os.path.join(os.environ['OUTPUT_DIR'], 'env.json'), 'w').write(json.dumps(dict(os.environ)))\n"
    report = runner.run_submission(standin(tmp_path / "s", source), one, tmp_path / "out", env={"NDIF_API_KEY": "key", "NDIF_HOST": "https://ndif.test"}, echo=False)
    seen = json.loads((tmp_path / "out/first/env.json").read_text())

    assert report.ok
    assert seen["DATASET_NAME"] == "first" and seen["MODEL_ID"] == "some/model"
    assert Path(seen["DATASET_PATH"], "plan.jsonl").is_file()
    assert seen["NDIF_API_KEY"] == "key" and seen["NDIF_HOST"] == "https://ndif.test"
    assert not [name for name in seen if name.startswith("LEADERBOARD_")]


@pytest.mark.parametrize(
    "source, reason",
    [
        ("raise SystemExit(3)", "exited with code 3"),
        ("pass", "without writing anything"),
        ("import time; time.sleep(60)", "timed out after 1s"),
        ("import os; open(os.environ['OUTPUT_DIR'] + '/big', 'wb').write(b'0' * 2_000_000)", "the limit is 1 MB"),
    ],
)
def test_failures_are_reported_with_a_reason(tmp_path, one, source, reason, standin):
    report = runner.run_submission(standin(tmp_path / "s", source), one, tmp_path / "out", echo=False, timeout_per_dataset=1, max_output_mb=1)
    assert not report.ok and reason in report.datasets[0].reason
    assert report.datasets[0].log_tail is None


def test_stops_at_the_first_failure(tmp_path, two, standin):
    report = runner.run_submission(standin(tmp_path / "s", "raise ValueError('what the method printed')"), two, tmp_path / "out", echo=False)
    assert not report.ok and [r.name for r in report.datasets] == ["first"]
    assert "what the method printed" not in report.to_json()


def test_log_tail_is_returned_only_when_revealing_errors(tmp_path, one, standin):
    report = runner.run_submission(standin(tmp_path / "s", "raise ValueError('what went wrong')"), one, tmp_path / "out", echo=False, reveal_errors=True)
    assert "what went wrong" in report.datasets[0].log_tail


def test_the_starter_is_a_valid_entry():
    assert runner.find_entry(Path(__file__).resolve().parent.parent / "submission").name == "submission.yaml"


def test_a_submission_needs_an_entry_file(tmp_path, one):
    (tmp_path / "s").mkdir()
    (tmp_path / "s" / "main.py").write_text("print('an entry of the old kind')\n")
    report = runner.run_submission(tmp_path / "s", one, tmp_path / "out", echo=False)
    assert not report.ok and report.datasets[0].reason == "a submission needs a submission.yaml at its top level"


@pytest.mark.parametrize(
    "entry, problem",
    [
        ("lens: lenses.logit_lens\nlayers: [12, 47", "not valid YAML"),
        ("- lenses.logit_lens\n", "it needs two entries, lens and layers"),
        ("lens: lenses.logit_lens\nlayer: [12]\n", "there is no layers entry (found: lens, layer)"),
        ("lens: logit_lens\nlayers: [12]\n", "lens must be module.function, such as lenses.logit_lens, not 'logit_lens'"),
        ("lens: [lenses.logit_lens]\nlayers: [12]\n", "lens must be module.function"),
        ("lens: lens.logit_lens\nlayers: [12]\n", "lens names lens.logit_lens, but the submission has no lens.py"),
        ("lens: lenses.logit_lens\nlayers: 12\n", "layers must be a list of layer visits, such as [12, 24, 36], not 12"),
        ("lens: lenses.logit_lens\nlayers: [12, '24', 36.0, true, -1]\n", "layers must be whole numbers from 0 up, not '24', 36.0, True, -1"),
        ("lens: lenses.logit_lens\nlayers: []\n", "layers lists 0 layer visits; a lens reads 1 to 10"),
        ("lens: lenses.logit_lens\nlayers: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]\n", "layers lists 11 layer visits; a lens reads 1 to 10"),
        ("lens: lenses.logit_lens\nlayers: [24, 12]\n", "layers must be in ascending order with no layer visit twice, not [24, 12]"),
        ("lens: lenses.logit_lens\nlayers: [12, 12]\n", "layers must be in ascending order with no layer visit twice"),
    ],
)
def test_a_mistake_in_submission_yaml_is_named_before_anything_runs(tmp_path, one, entry, problem):
    submission = function_entry(tmp_path / "s", entry)
    with pytest.raises(ValueError, match=re.escape(f"submission.yaml: {problem}")):
        runner.find_entry(submission)
    report = runner.run_submission(submission, one, tmp_path / "out", echo=False)
    assert not report.ok and problem in report.datasets[0].reason and not (tmp_path / "out/first.log").exists()


@pytest.mark.parametrize(
    "lens, problem",
    [
        ("lenses.logit_lenz", "lenses.py has no logit_lenz. Its functions: fetch, logit_lens"),
        ("lenses.LAYERS", "LAYERS is not a function in lenses.py"),
    ],
)
def test_a_lens_that_is_not_a_function_of_its_module_is_named_in_the_log(tmp_path, one, lens, problem):
    """This is found by the real script, once it has imported the submission's module."""
    submission = function_entry(tmp_path / "s", f"lens: {lens}\nlayers: [12]\n")
    report = runner.run_submission(submission, one, tmp_path / "out", echo=False, reveal_errors=True)
    assert not report.ok and report.datasets[0].reason == "exited with code 1"
    assert f"submission.yaml: lens names {lens}" in report.datasets[0].log_tail and problem in report.datasets[0].log_tail
    assert "Traceback" not in report.datasets[0].log_tail


def test_a_request_is_bounded_in_questions_and_in_images(monkeypatch):
    """Questions that read the same images count them once, and a question with more images
    than a request may carry still gets a request, to itself."""
    from runner import lens

    monkeypatch.setattr(lens, "QUESTIONS_PER_REQUEST", 3)
    monkeypatch.setattr(lens, "IMAGES_PER_REQUEST", 2)
    text = [{"id": f"text-{n}"} for n in range(4)]
    paired = [{"id": f"pair-{n}", "images": [f"{n // 2}-a.png", f"{n // 2}-b.png"]} for n in range(4)]
    wide = [{"id": "wide", "images": ["x.png", "y.png", "z.png"]}]

    requests = [[question["id"] for question in batch] for batch in lens.batches(text + paired + wide)]
    assert requests == [["text-0", "text-1", "text-2"], ["text-3", "pair-0", "pair-1"], ["pair-2", "pair-3"], ["wide"]]
