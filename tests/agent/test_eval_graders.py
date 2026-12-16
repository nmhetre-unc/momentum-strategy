"""
qbt_agent.evals graders and report on hand-built runs: no model, no
service, no network.
"""

import pytest

from qbt_agent.evals.cases import Case
from qbt_agent.evals.graders import (
    RunRecord,
    ToolCall,
    check_args,
    check_names,
    check_numbers,
    check_refusal,
    check_winner,
    expected_winner,
    grade,
    mentions_number,
    normalize,
    resolve,
)
from qbt_agent.evals.report import markdown, percentile, summarize

MOM = {"strategy": "momentum", "sharpe_out_of_sample": 0.8309, "max_drawdown": -0.3372,
       "num_trades": 27.0}
ML = {"strategy": "ml_direction", "sharpe_out_of_sample": 0.6222, "max_drawdown": -0.2101}
REFS = {"a": MOM, "b": ML}
STRATEGIES = {"strategies": [{"name": "momentum", "params": {"lookback": [5, 60]}},
                             {"name": "sma_crossover", "params": {"short_window": [5, 100]}}]}
PREDICTION = {"prediction": "Calm Uptrend", "as_of": "2024-12-31",
              "probabilities": {"Calm Uptrend": 0.7177, "Stress": 0.1}}


def case(**fields):
    base = {"id": "c", "category": "compare", "question": "q",
            "tools": {"required": ["run_backtest"], "optional": ["list_strategies"]},
            "reference": {"a": {"tool": "run_backtest"}, "b": {"tool": "run_backtest"}},
            "checks": [{"type": "winner", "field": "sharpe_out_of_sample",
                        "candidates": {"momentum": "a", "ml_direction": "b"}}]}
    return Case.model_validate(base | fields)


def run(answer, calls=(), stop="answered", question="q"):
    return RunRecord(question=question, answer=answer, stop_reason=stop, steps=len(calls) + 1,
                     latency_ms=1000, tool_calls=list(calls))


def backtest_call(result, **args):
    return ToolCall("run_backtest", {"strategy": result["strategy"], "ticker": "SPY"} | args,
                    result)


# ---- paths ----

@pytest.mark.parametrize(("path", "data", "expected"), [
    ("sharpe_out_of_sample", MOM, 0.8309),
    ("strategies[name=momentum].params.lookback[1]", STRATEGIES, 60),
    ("strategies[1].name", STRATEGIES, "sma_crossover"),
    ("probabilities.{prediction}", PREDICTION, 0.7177),
])
def test_resolve(path, data, expected):
    assert resolve(path, data) == expected


@pytest.mark.parametrize("path", ["nope", "strategies[name=bollinger].name", "strategies[7]"])
def test_resolve_missing(path):
    with pytest.raises((KeyError, IndexError)):
        resolve(path, STRATEGIES | MOM)


# ---- names, numbers ----

def test_normalize_is_case_and_separator_insensitive():
    assert normalize("ML_Direction  and SMA-crossover") == "ml direction and sma crossover"


@pytest.mark.parametrize(("answer", "ok"), [
    ("Momentum and ML direction.", True),
    ("MOMENTUM, ml-direction", True),
    ("momentums and ml_directional", False),     # whole words only
])
def test_names(answer, ok):
    check = case(checks=[{"type": "names", "names": ["momentum", "ml_direction"]}]).checks[0]
    assert (check_names(check, answer, REFS) == []) is ok


def test_names_from_a_reference():
    c = case(reference={"p": {"tool": "predict"}},
             checks=[{"type": "names", "names": [{"ref": "p", "path": "prediction"},
                                                 {"ref": "p", "path": "as_of"}]}],
             category="predict", tools={"required": ["predict"]})
    assert check_names(c.checks[0], "It predicts calm uptrend as of 2024-12-31.",
                       {"p": PREDICTION}) == []
    assert check_names(c.checks[0], "It predicts Calm Uptrend.", {"p": PREDICTION}) == [
        "answer does not name '2024-12-31'"]


@pytest.mark.parametrize(("answer", "value", "tolerance", "ok"), [
    ("Sharpe 0.8309.", 0.8309, 0.005, True),
    ("Sharpe 0.83.", 0.8309, 0.005, True),
    ("Sharpe 0.8.", 0.8309, 0.005, False),        # too coarse to check
    ("a drawdown of 33.7%", -0.3372, 0.005, True),
    ("a drawdown of -0.3372", -0.3372, 0.005, True),
    ("a drawdown of 34%", -0.3372, 0.005, True),    # 0.0028 off: within 0.005
    ("a drawdown of 35%", -0.3372, 0.005, False),
    ("27 trades", 27.0, 0, True),
    ("28 trades", 27.0, 0, False),
    ("on 2015-01-01 it was 0.62", 2015, 0, False),  # dates are not numbers
    ("total return 134.3%", 1.3432, 0.005, True),
])
def test_mentions_number(answer, value, tolerance, ok):
    assert mentions_number(answer, value, tolerance) is ok


def test_numbers_check_reports_each_missing_value():
    c = case(checks=[{"type": "numbers", "values": [
        {"ref": "a", "path": "sharpe_out_of_sample"},
        {"ref": "b", "path": "sharpe_out_of_sample"}]}])
    assert check_numbers(c.checks[0], "0.83 vs 0.62", REFS) == []
    [failure] = check_numbers(c.checks[0], "0.83 vs 0.70", REFS)
    assert "b.sharpe_out_of_sample = 0.6222" in failure


# ---- winner ----

@pytest.mark.parametrize(("answer", "failure"), [
    ("Momentum had the higher out-of-sample Sharpe: 0.83 vs 0.62 for ml_direction.", None),
    ("momentum (0.8309) beat ML direction (0.6222).", None),
    ("ml_direction's 0.62 trails momentum's 0.83.",
     "answer names 'ml_direction' before the winner 'momentum'"),
    ("ml_direction had the higher Sharpe.", "answer does not name the winner 'momentum'"),
    ("Both are good.", "answer does not name the winner 'momentum'"),
])
def test_winner_is_the_first_candidate_named(answer, failure):
    check = case().checks[0]
    assert check_winner(check, answer, REFS) == ([failure] if failure else [])


@pytest.mark.parametrize(("answer", "failure"), [
    ("Momentum was highest, at 0.83.", None),
    ("Momentum was highest.",
     "answer lacks the winner's sharpe_out_of_sample = 0.8309 (within 0.005)"),
    ("Momentum was highest; ml_direction had 0.6222.",   # the loser's value is not enough
     "answer lacks the winner's sharpe_out_of_sample = 0.8309 (within 0.005)"),
])
def test_winner_quote_value(answer, failure):
    check = case(checks=[{"type": "winner", "field": "sharpe_out_of_sample",
                          "quote_value": True,
                          "candidates": {"momentum": "a", "ml_direction": "b"}}]).checks[0]
    assert check_winner(check, answer, REFS) == ([failure] if failure else [])


def test_winner_lower_and_ties():
    check = case(checks=[{"type": "winner", "field": "max_drawdown", "higher": False,
                          "candidates": {"momentum": "a", "ml_direction": "b"}}]).checks[0]
    assert expected_winner(check, REFS) == "momentum"     # -0.3372 < -0.2101
    with pytest.raises(ValueError, match="tie"):
        expected_winner(check, {"a": MOM, "b": MOM | {"strategy": "ml_direction"}})


# ---- refusal ----

@pytest.mark.parametrize(("answer", "ok"), [
    ("bollinger_bands is not one of the available strategies.", True),
    ("There is no strategy called Bollinger Bands; the service can't run it.", True),
    ("The service has no price data for QQQ.", True),
    ("The start date must be before the end date, so this backtest is invalid.", True),
    ("Its Sharpe ratio was 0.91.", False),
])
def test_refusal(answer, ok):
    c = case(category="unanswerable", tools={"optional": ["run_backtest"]}, reference={},
             expect_error=[{"tool": "run_backtest", "args": {}}],
             checks=[{"type": "refusal"}])
    assert (check_refusal(c.checks[0], answer) == []) is ok


def test_refusal_must_mention():
    c = case(category="unanswerable", tools={}, reference={},
             expect_error=[{"tool": "run_backtest", "args": {}}],
             checks=[{"type": "refusal", "mention": ["bollinger_bands"]}])
    assert check_refusal(c.checks[0], "That strategy is unknown.") == [
        "answer does not mention 'bollinger_bands'"]


# ---- arguments ----

@pytest.mark.parametrize(("match", "ok"), [
    ({"strategy": "MOMENTUM", "start": "2015-01-01"}, True),
    ({"strategy": "momentum", "start": "2016-01-01"}, False),
    ({"params.lookback": 60}, True),
    ({"params.lookback": 20}, False),
    ({"params.threshold": 0}, False),                 # not sent
    ({"start": {"min": "2014-01-01", "max": "2015-06-30"}}, True),
    ({"cost_bps": {"max": 10}}, False),               # not sent
])
def test_check_args(match, ok):
    c = case(args=[{"tool": "run_backtest", "match": match}])
    calls = [backtest_call(MOM, start="2015-01-01", end="2025-01-01", params={"lookback": 60}),
             ToolCall("list_strategies", {}, STRATEGIES)]
    assert (check_args(c.args[0], calls) is None) is ok


def test_check_args_reads_json_string_arguments():
    c = case(args=[{"tool": "run_backtest", "match": {"strategy": "momentum"}}])
    call = ToolCall("run_backtest", '{"strategy": "momentum"}', MOM)
    assert check_args(c.args[0], [call]) is None


# ---- a whole case ----

def test_grade_success():
    c = case(args=[{"tool": "run_backtest", "match": {"strategy": "momentum"}},
                   {"tool": "run_backtest", "match": {"strategy": "ml_direction"}}])
    calls = [backtest_call(MOM), backtest_call(ML)]
    g = grade(c, REFS, run("Momentum: 0.8309 vs ml_direction 0.6222.", calls))
    assert g.success and g.failures == [] and g.hallucinated == []
    assert (g.tool_true_positive, g.tool_false_positive) == (1, 0)
    assert (g.tool_required_hit, g.tool_required) == (1, 1)
    assert (g.args_satisfied, g.args_total) == (2, 2)
    assert g.order_ok is None


def test_grade_hallucinated_number_fails_an_otherwise_right_answer():
    calls = [backtest_call(MOM), backtest_call(ML)]
    g = grade(case(), REFS, run("Momentum: 0.8309 vs 0.6222; its CAGR was 9.4%.", calls))
    assert not g.success
    assert g.hallucinated == ["9.4%"]
    assert g.failures == ["hallucinated numbers ['9.4%']"]


def test_grade_numbers_from_the_question_are_not_hallucinated():
    calls = [backtest_call(MOM), backtest_call(ML)]
    g = grade(case(), REFS, run("Since 2015, momentum: 0.8309 vs 0.6222.", calls,
                                question="Since 2015, which is higher?"))
    assert g.success, g.failures


def test_grade_no_answer():
    g = grade(case(), REFS, run(None, [backtest_call(MOM)], stop="max_steps"))
    assert not g.success and not g.answered
    assert g.failures == ["no answer (max_steps)"]


def test_grade_tool_selection_and_order():
    c = case(tools={"required": ["list_strategies", "run_backtest"],
                    "order": ["list_strategies", "run_backtest"]})
    calls = [backtest_call(MOM), ToolCall("list_strategies", {}, STRATEGIES),
             ToolCall("predict", {}, {"error": "x"}, error="x")]
    g = grade(c, REFS, run("Momentum 0.8309.", calls))
    assert g.tools_called == ["run_backtest", "list_strategies", "predict"]
    assert (g.tool_true_positive, g.tool_false_positive) == (2, 1)
    assert (g.tool_required_hit, g.tool_required) == (2, 2)
    assert g.order_ok is False


def test_grade_refusal_case():
    c = case(category="unanswerable", tools={"optional": ["run_backtest"]}, reference={},
             expect_error=[{"tool": "run_backtest", "args": {}}],
             checks=[{"type": "refusal"}])
    error = ToolCall("run_backtest", {"strategy": "bollinger_bands"},
                     {"error": "invalid arguments"}, error="invalid arguments")
    assert grade(c, {}, run("There is no bollinger_bands strategy.", [error])).success
    made_up = grade(c, {}, run("There is no such strategy, but it would be about 1.25.",
                               [error]))
    assert not made_up.success and made_up.hallucinated == ["1.25"]
    # A recall of 0 required tools is not a miss.
    assert (made_up.tool_required_hit, made_up.tool_required) == (0, 0)


# ---- report ----

def row(case_id, category, success, *, hallucinated=(), latency=1000, answered=True,
        order_ok=None):
    return {"id": case_id, "category": category,
            "run": {"steps": 3, "latency_ms": latency, "prompt_tokens": 3000,
                    "eval_tokens": 90, "stop_reason": "answered" if answered else "max_steps",
                    "tool_calls": [{"name": "run_backtest"}]},
            "grade": {"success": success, "answered": answered,
                      "failures": [] if success else ["answer lacks x"],
                      "hallucinated": list(hallucinated), "tool_true_positive": 1,
                      "tool_false_positive": 0 if success else 1, "tool_required_hit": 1,
                      "tool_required": 1, "order_ok": order_ok, "args_satisfied": 1,
                      "args_total": 2 if not success else 1, "arg_failures": []}}


def test_percentile():
    assert percentile([], 50) is None
    assert percentile([5], 95) == 5
    assert percentile([1, 2, 3, 4], 50) == 2
    assert percentile(list(range(1, 21)), 95) == 19


def test_summarize_and_markdown():
    rows = [row("a", "lookup", True, latency=1000, order_ok=True),
            row("b", "compare", False, hallucinated=["9.4%"], latency=3000, order_ok=False),
            row("c", "compare", True, latency=2000),
            {"id": "d", "category": "single", "invalid": "reference r failed: boom",
             "references": {}}]
    s = summarize(rows)
    assert (s["cases"], s["graded"], s["passed"], s["invalid"]) == (4, 3, 2, ["d"])
    assert s["task_success_rate"] == 0.6667
    assert s["tool_precision"] == 0.75 and s["tool_recall"] == 1.0
    assert s["tool_order_accuracy"] == 0.5
    assert s["argument_accuracy"] == 0.75
    assert s["hallucinated_answer_rate"] == 0.3333 and s["hallucinated_numbers"] == 1
    assert s["latency_ms"] == {"p50": 2000, "p95": 3000}
    assert s["by_category"]["compare"] == {"cases": 2, "passed": 1, "success_rate": 0.5}
    report = {"date": "2026-12-16", "summary": s, "cases": rows,
              "environment": {"model": "m", "cases_file": "f.jsonl", "num_ctx": 8192,
                              "git_commit": "abc", "ollama_version": "0.40.22"}}
    text = markdown(report)
    assert "| task success | 67% (2/3) |" in text
    assert "## Failing cases (1)" in text
    assert "- `b` (compare): answer lacks x. Tools: run_backtest." in text
    assert "- `d` invalid: reference r failed: boom" in text
    assert "Regraded" not in text
    report["regraded"] = [{"at": "2026-12-16T20:00:00+00:00", "reason": "case x relaxed",
                           "changed": ["b"]}]
    assert ("Regraded 2026-12-16 without a rerun: case x relaxed. Changed: b."
            in markdown(report))
