from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_eval import compute_metrics, parse_label, select_sample  # noqa: E402
from app.retrieval import load_split  # noqa: E402


def test_parse_label_json_and_plain():
    assert parse_label('{"label": "bug"}') == "bug"
    assert parse_label('The answer is "feature".') == "feature"
    assert parse_label("I think this is a question.") == "question"
    assert parse_label("") is None


def test_compute_metrics_handles_errors():
    rows = [
        {"gold": "bug", "pred": "bug"},
        {"gold": "feature", "pred": None},
        {"gold": "question", "pred": "bug"},
    ]
    m = compute_metrics(rows)
    assert m["n"] == 3
    assert m["errors"] == 1
    assert m["accuracy"] == round(1 / 3, 4)
    assert 0 < m["macro_f1"] < 1


def test_stratified_sample():
    test = load_split("test")
    s = select_sample(test, 6, 42)
    assert len(s) == 6
    assert {r.label for r in s} == {"bug", "feature", "question"}
    assert sum(1 for r in s if r.label == "bug") == 2
