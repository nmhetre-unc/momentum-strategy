"""
The committed eval cases (evals/agent/cases.jsonl) and the case-file
validation.
"""

import json
from collections import Counter
from pathlib import Path

import pytest

from qbt_agent.evals.cases import DEFAULT_CASES, Case, CaseFileError, load_cases
from qbt_service.models import SERVED_STRATEGIES

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def cases():
    return load_cases(ROOT / DEFAULT_CASES)


def test_the_committed_cases(cases):
    assert len(cases) == 30
    assert Counter(c.category for c in cases) == {
        "lookup": 5, "single": 6, "compare": 6, "predict": 3, "multi": 5, "unanswerable": 5}
    # E1's failure stays in the suite.
    assert any(c.id == "predict-latest" for c in cases)


def test_answerable_cases_use_served_strategies(cases):
    for case in cases:
        if case.category == "unanswerable":
            continue
        for ref in case.reference.values():
            if ref.tool == "run_backtest":
                assert ref.args["strategy"] in SERVED_STRATEGIES, case.id
        for constraint in case.args:
            strategy = constraint.match.get("strategy")
            assert strategy is None or strategy in SERVED_STRATEGIES, case.id


def test_compare_cases_check_the_winner_and_both_numbers(cases):
    for case in cases:
        if case.category == "compare":
            assert [c.type for c in case.checks] == ["winner", "numbers"], case.id


def line(**fields):
    base = {"id": "a", "category": "single", "question": "q",
            "tools": {"required": ["run_backtest"]},
            "reference": {"r": {"tool": "run_backtest", "args": {}}},
            "checks": [{"type": "numbers", "values": [{"ref": "r", "path": "cagr"}]}]}
    return json.dumps(base | fields)


@pytest.mark.parametrize(("fields", "message"), [
    ({"checks": [{"type": "numbers", "values": [{"ref": "x", "path": "cagr"}]}]},
     "undefined references"),
    ({"checks": [{"type": "refusal"}]}, "refusal checks belong"),
    ({"category": "unanswerable", "checks": [{"type": "refusal"}]}, "expected to fail"),
    ({"tools": {"required": ["predict"], "optional": ["predict"]}}, "both required"),
    ({"tools": {"required": ["predict"], "order": ["run_backtest"]}}, "order may only"),
    ({"tools": {"required": ["delete_everything"]}}, "delete_everything"),
    ({"checks": [{"type": "winner", "field": "cagr", "candidates": {"x": "r"}}]},
     "two or more"),
    ({"checks": []}, "at least 1"),
    ({"id": "Has Spaces"}, "id"),
    ({"surprise": 1}, "surprise"),
])
def test_invalid_case_lines(tmp_path, fields, message):
    path = tmp_path / "cases.jsonl"
    path.write_text(line(id="ok") + "\n" + line(**fields) + "\n")
    with pytest.raises(CaseFileError, match=message) as info:
        load_cases(path)
    assert f"{path}:2:" in str(info.value)


def test_duplicate_ids_and_empty_file(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text(line() + "\n\n" + line() + "\n")
    with pytest.raises(CaseFileError, match="duplicate case ids"):
        load_cases(path)
    path.write_text("\n")
    with pytest.raises(CaseFileError, match="no cases"):
        load_cases(path)


def test_a_valid_line_round_trips():
    case = Case.model_validate_json(line())
    assert case.reference["r"].tool == "run_backtest"
