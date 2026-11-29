"""Default entry routing and failure reporting without GPU work."""
import json

import pytest

from lattice_joint import run
from lattice_joint.merged import pipeline


@pytest.mark.parametrize("passed, expected", [(True, 0), (False, 1)])
def test_default_entry_uses_merged_and_reports_validation(tmp_path, monkeypatch, passed, expected):
    calls = []
    monkeypatch.setattr(run, "prepare", lambda: None)

    def fake(model, cache, **kwargs):
        calls.append((model, cache, kwargs))
        return {"model": model, "pipeline": "after", "validated": {"passed": passed}}

    monkeypatch.setattr(pipeline, "run", fake)
    out, cache = tmp_path / "out", tmp_path / "cache"
    code = run.main(["--model", "triangular_frame6", "--quiet", "--cache-dir", str(cache),
                     "--output-dir", str(out), "--k", "16", "--chunk", "4",
                     "--no-prices", "--no-merge", "--goal-pos", "0.373,0,0.007"])
    assert code == expected
    model, actual_cache, options = calls[0]
    assert model == "triangular_frame6" and actual_cache == cache
    assert options["k"] == 16 and options["chunk"] == 4
    assert options["prices"] is False and options["merge"] is False
    assert options["goal_pos"] == (0.373, 0, 0.007)
    assert options["verbose"] is False
    saved = json.loads((out / "triangular_frame6.json").read_text())
    assert saved["validated"]["passed"] is passed
    assert saved["config"]["cache_dir"] == str(cache)


def test_no_plan_is_saved_and_returns_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "prepare", lambda: None)
    monkeypatch.setattr(pipeline, "run", lambda *a, **kw: {"U": None, "validated": None, "status": "no_plan"})
    assert run.main(["--output-dir", str(tmp_path)]) == 1
    assert json.loads((tmp_path / "triangular_frame6.json").read_text())["status"] == "no_plan"
