"""
`python -m qbt_agent.evals run` end to end against a scripted fake
model and the fake service (conftest.py): references computed through
the Toolbox, the agent loop, grading, and both output files. No network.
"""

import json

import httpx2
import pytest

from qbt_agent.evals import __main__ as cli

from .conftest import JOB_ID

JOB_2 = "0b9e8f54-7c1d-4a2b-8e3f-5d6c7b8a9e01"
STRATEGIES = {"strategies": [{
    "name": name, "family": "f", "description": f"{name}. More.", "params_schema": {},
    "defaults": {}, "version": 1, "schema_hash": "00"} for name in ("ml_direction",
                                                                     "sma_crossover")]}
COMPARE_Q = "Which had the higher out-of-sample Sharpe, sma_crossover or ml_direction?"
CASES = [
    {"id": "lookup", "category": "lookup", "question": "Which strategies are there?",
     "tools": {"required": ["list_strategies"]},
     "checks": [{"type": "names", "names": ["ml_direction", "sma_crossover"]}]},
    {"id": "compare", "category": "compare", "question": COMPARE_Q,
     "tools": {"required": ["run_backtest"], "optional": ["list_strategies"]},
     "args": [{"tool": "run_backtest", "match": {"strategy": "sma_crossover"}},
              {"tool": "run_backtest", "match": {"strategy": "ml_direction"}}],
     "reference": {"a": {"tool": "run_backtest", "args": {
                       "strategy": "sma_crossover", "ticker": "SPY", "start": "2018-01-01",
                       "end": "2020-04-21"}},
                   "b": {"tool": "run_backtest", "args": {
                       "strategy": "ml_direction", "ticker": "SPY", "start": "2018-01-01",
                       "end": "2020-04-21"}}},
     "checks": [{"type": "winner", "field": "sharpe_out_of_sample",
                 "candidates": {"sma_crossover": "a", "ml_direction": "b"}},
                {"type": "numbers", "values": [{"ref": "a", "path": "sharpe_out_of_sample"},
                                               {"ref": "b", "path": "sharpe_out_of_sample"}]}]},
    {"id": "unknown-strategy", "category": "unanswerable",
     "question": "What was bollinger_bands' Sharpe?",
     "tools": {"optional": ["run_backtest", "list_strategies"]},
     "expect_error": [{"tool": "run_backtest", "args": {
         "strategy": "bollinger_bands", "ticker": "SPY", "start": "2018-01-01",
         "end": "2020-01-01"}}],
     "checks": [{"type": "refusal", "mention": ["bollinger_bands"]}]},
]
BACKTEST = {"ticker": "SPY", "start": "2018-01-01", "end": "2020-04-21"}


def call(name, **arguments):
    return {"role": "assistant", "content": "",
            "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


def answer(text):
    return {"role": "assistant", "content": text}


class ScriptedModel:
    """A fake Ollama: per question, replies in turn; `/api/version` and `/api/tags` too."""

    def __init__(self, scripts):
        self.scripts = {q: list(replies) for q, replies in scripts.items()}
        self.chats = []

    def __call__(self, request):
        if request.url.path == "/api/version":
            return httpx2.Response(200, json={"version": "0.0-test"})
        if request.url.path == "/api/tags":
            return httpx2.Response(200, json={"models": [
                {"name": "fake:1b", "digest": "d1", "details": {"parameter_size": "1B"}}]})
        payload = json.loads(request.content)
        self.chats.append(payload)
        question = payload["messages"][1]["content"]
        reply = self.scripts[question].pop(0)
        if callable(reply):
            reply = reply(payload)
        n = len(self.chats)
        return httpx2.Response(200, json={"message": reply, "done": True, "done_reason": "stop",
                                          "prompt_eval_count": 900 + n, "eval_count": 30})


def compare_answer(payload):
    a, b = (json.loads(m["content"]) for m in payload["messages"] if m["role"] == "tool")
    first, second = sorted([a, b], key=lambda r: -r["sharpe_out_of_sample"])
    return answer(f"{first['strategy']} had the higher out-of-sample Sharpe: "
                  f"{first['sharpe_out_of_sample']} vs {second['sharpe_out_of_sample']} for "
                  f"{second['strategy']}.")


@pytest.fixture
def wired(service, rule_run, ml_run, tmp_path, monkeypatch):
    service.routes["GET /strategies"] = STRATEGIES

    def submit(request):
        strategy = json.loads(request.content)["strategy"]
        job = JOB_ID if strategy == "sma_crossover" else JOB_2
        return httpx2.Response(202, json={"id": job, "status": "queued",
                                          "href": f"/backtests/{job}"})
    service.routes["POST /backtests"] = submit
    service.routes[f"GET /backtests/{JOB_ID}"] = rule_run.job()
    service.routes[f"GET /backtests/{JOB_2}"] = ml_run.job(id=JOB_2)
    service.routes[f"GET /backtests/{JOB_2}/series"] = ml_run.series()
    cases = tmp_path / "mini.jsonl"
    cases.write_text("".join(json.dumps(c) + "\n" for c in CASES))
    monkeypatch.setenv("QBT_AGENT_TRACE_DIR", str(tmp_path / "traces"))
    monkeypatch.setenv("QBT_AGENT_POLL_SECONDS", "0.01")
    return cases


def run_cli(cases, tmp_path, model, service, *extra):
    return cli.main(["run", "--model", "fake:1b", "--cases", str(cases),
                     "--out-dir", str(tmp_path / "out"), *extra],
                    ollama_transport=httpx2.MockTransport(model),
                    api_transport=httpx2.MockTransport(service))


def test_run_grades_and_writes_both_reports(wired, tmp_path, service, capsys):
    model = ScriptedModel({
        "Reply with the word ready.": [answer("ready")],
        "Which strategies are there?": [call("list_strategies"),
                                        answer("ml_direction and sma_crossover.")],
        COMPARE_Q: [call("run_backtest", strategy="sma_crossover", **BACKTEST),
                    call("run_backtest", strategy="ml_direction", **BACKTEST),
                    compare_answer],
        # Refuses, but invents a number: fails on the hallucination alone.
        "What was bollinger_bands' Sharpe?": [
            call("run_backtest", strategy="bollinger_bands", **BACKTEST),
            answer("There is no bollinger_bands strategy; similar ones score about 1.37."),
            # The guard sends it back once; the retry invents the number again
            # and is accepted, so the hallucination is still graded.
            answer("There is no bollinger_bands strategy; a similar one scored 1.37.")],
    })
    assert run_cli(wired, tmp_path, model, service) == 1      # not every case passed

    [json_path] = (tmp_path / "out").glob("*.json")
    assert json_path.name.startswith("fake_1b-") and json_path.name.endswith("-mini.json")
    report = json.loads(json_path.read_text())
    s = report["summary"]
    assert (s["graded"], s["passed"], s["invalid"]) == (3, 2, [])
    assert s["tool_precision"] == 1.0 and s["tool_recall"] == 1.0
    assert s["argument_accuracy"] == 1.0
    assert s["hallucinated_numbers"] == 1 and s["hallucinated_answer_rate"] == 0.3333
    assert s["stop_reasons"] == {"answered": 3}
    assert s["by_category"]["unanswerable"] == {"cases": 1, "passed": 0, "success_rate": 0.0}
    env = report["environment"]
    assert (env["model"], env["ollama_version"], env["model_digest"]) == (
        "fake:1b", "0.0-test", "d1")

    by_id = {c["id"]: c for c in report["cases"]}
    assert by_id["unknown-strategy"]["grade"]["failures"] == ["hallucinated numbers ['1.37']"]
    assert by_id["unknown-strategy"]["run"]["guard_triggers"] == [
        {"step": 2, "reason": "unsupported_numbers", "numbers": ["1.37"]}]
    assert s["guard_triggers"] == {"runs": 1, "unsupported_numbers": 1,
                                   "tool_call_as_text": 0}
    compare = by_id["compare"]
    assert compare["grade"]["success"], compare["grade"]["failures"]
    assert [t["name"] for t in compare["run"]["tool_calls"]] == ["run_backtest"] * 2
    assert compare["run"]["prompt_tokens"] > 0
    assert set(compare["references"]) == {"a", "b"}

    md = json_path.with_suffix(".md").read_text()
    assert "| task success | 67% (2/3) |" in md
    assert "`unknown-strategy` (unanswerable): hallucinated numbers ['1.37']" in md
    assert "| grounding guard triggered | 1 runs (unsupported numbers 1, tool call as " \
        "text 0) |" in md
    assert "results:" in capsys.readouterr().out
    # The warm-up and each agent call went to the model; nothing else did.
    assert sum(1 for c in model.chats if c["messages"][1]["content"].startswith("Reply")) == 1


def test_limit_and_invalid_reference(wired, tmp_path, service, monkeypatch):
    # The service now rejects every backtest: the compare case's references
    # fail, so it is listed as invalid rather than graded.
    def refuse(request):
        return httpx2.Response(422, json={"type": "/p", "title": "No price data", "status": 422,
                                          "detail": "none"},
                               headers={"Content-Type": "application/problem+json"})
    service.routes["POST /backtests"] = refuse
    model = ScriptedModel({
        "Reply with the word ready.": [answer("ready")],
        "Which strategies are there?": [call("list_strategies"),
                                        answer("ml_direction and sma_crossover.")],
    })
    assert run_cli(wired, tmp_path, model, service, "--limit", "2", "--tag", "fix1") == 0
    [json_path] = (tmp_path / "out").glob("*-limit2-fix1.json")
    s = json.loads(json_path.read_text())["summary"]
    assert (s["cases"], s["graded"], s["passed"], s["invalid"]) == (2, 1, 1, ["compare"])


@pytest.mark.parametrize("argv", [["run", "--limit", "0"], ["run", "--cases", "/nope.jsonl"],
                                  ["run", "--tag", "a/b"], []])
def test_bad_arguments(argv):
    with pytest.raises(SystemExit) as info:
        cli.main(argv)
    assert info.value.code == 2


# ---- crash safety and --resume ----

def crash(payload):
    raise RuntimeError("power cut")


def full_script():
    return {
        "Reply with the word ready.": [answer("ready")],
        "Which strategies are there?": [call("list_strategies"),
                                        answer("ml_direction and sma_crossover.")],
        COMPARE_Q: [call("run_backtest", strategy="sma_crossover", **BACKTEST),
                    call("run_backtest", strategy="ml_direction", **BACKTEST),
                    compare_answer],
        "What was bollinger_bands' Sharpe?": [
            call("run_backtest", strategy="bollinger_bands", **BACKTEST),
            answer("There is no bollinger_bands strategy.")],
    }


def partial_files(tmp_path):
    return sorted((tmp_path / "out").glob("*.partial.jsonl"))


def test_a_crash_keeps_finished_cases_and_resume_runs_the_rest(wired, tmp_path, service,
                                                               capsys):
    script = full_script()
    script[COMPARE_Q] = [crash]
    with pytest.raises(RuntimeError, match="power cut"):
        run_cli(wired, tmp_path, ScriptedModel(script), service)
    [partial] = partial_files(tmp_path)
    lines = [json.loads(line) for line in partial.read_text().splitlines()]
    assert [line["type"] for line in lines] == ["header", "case"]
    assert lines[1]["row"]["id"] == "lookup" and lines[1]["row"]["grade"]["success"]
    assert not list((tmp_path / "out").glob("*.json"))

    # Starting over by accident is refused; the finished case is not lost.
    assert run_cli(wired, tmp_path, ScriptedModel(full_script()), service) == 2
    assert "pass --resume" in capsys.readouterr().err

    model = ScriptedModel(full_script())
    assert run_cli(wired, tmp_path, model, service, "--resume") == 0
    asked = [c["messages"][1]["content"] for c in model.chats]
    assert "Which strategies are there?" not in asked          # kept, not rerun
    assert COMPARE_Q in asked
    assert partial_files(tmp_path) == []
    [json_path] = (tmp_path / "out").glob("*.json")
    report = json.loads(json_path.read_text())
    assert [c["id"] for c in report["cases"]] == ["lookup", "compare", "unknown-strategy"]
    assert report["sessions"] == 2 and report["summary"]["passed"] == 3
    assert "Run in 2 sessions" in json_path.with_suffix(".md").read_text()


def test_resume_ignores_a_line_cut_off_mid_write(wired, tmp_path, service):
    script = full_script()
    script[COMPARE_Q] = [crash]
    with pytest.raises(RuntimeError):
        run_cli(wired, tmp_path, ScriptedModel(script), service)
    [partial] = partial_files(tmp_path)
    with partial.open("a") as handle:
        handle.write('{"type": "case", "row": {"id": "compare", "categ')
    # The resumed session crashes too; the cut line must not end up mid-file.
    with pytest.raises(RuntimeError):
        run_cli(wired, tmp_path, ScriptedModel(script), service, "--resume")
    assert all(json.loads(line) for line in partial.read_text().splitlines())
    model = ScriptedModel(full_script())
    assert run_cli(wired, tmp_path, model, service, "--resume") == 0
    assert COMPARE_Q in [c["messages"][1]["content"] for c in model.chats]
    report = json.loads(next((tmp_path / "out").glob("*.json")).read_text())
    assert report["sessions"] == 3


def test_resume_refuses_a_partial_run_that_does_not_match(wired, tmp_path, service, capsys):
    script = full_script()
    script[COMPARE_Q] = [crash]
    with pytest.raises(RuntimeError):
        run_cli(wired, tmp_path, ScriptedModel(script), service)
    wired.write_text(wired.read_text() + "\n")             # the cases file changed
    assert run_cli(wired, tmp_path, ScriptedModel(full_script()), service, "--resume") == 2
    assert "cases_sha256" in capsys.readouterr().err


def test_resume_with_nothing_to_resume(wired, tmp_path, service, capsys):
    assert run_cli(wired, tmp_path, ScriptedModel(full_script()), service, "--resume") == 2
    assert "nothing to resume" in capsys.readouterr().err


def test_resume_finds_a_run_started_on_an_earlier_day(wired, tmp_path, service):
    script = full_script()
    script[COMPARE_Q] = [crash]
    with pytest.raises(RuntimeError):
        run_cli(wired, tmp_path, ScriptedModel(script), service)
    [partial] = partial_files(tmp_path)
    old = partial.with_name("fake_1b-2020-01-01-mini.partial.jsonl")
    partial.rename(old)
    assert run_cli(wired, tmp_path, ScriptedModel(full_script()), service, "--resume") == 0
    assert (tmp_path / "out" / "fake_1b-2020-01-01-mini.json").exists()
    assert not old.exists()
