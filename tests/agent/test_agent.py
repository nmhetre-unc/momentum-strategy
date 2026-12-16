"""
qbt_agent.agent and the CLI: the loop against a scripted fake Ollama and
the fake service (conftest.py), so every path -- answer, step cap,
repeated call, recovery from bad arguments, model failure -- runs
without a model or a network.
"""

import json
from functools import partial

import httpx2
import pytest

import qbt_agent.__main__ as cli
from qbt_agent.agent import MAX_STEPS, SYSTEM_PROMPT, Agent, rank_backtests, unsupported_numbers
from qbt_agent.api_client import ApiClient
from qbt_agent.ollama import OllamaClient

from .conftest import JOB_ID

JOB_2 = "0b9e8f54-7c1d-4a2b-8e3f-5d6c7b8a9e01"
STRATEGIES = {"strategies": [{
    "name": name, "family": "f", "description": "d", "params_schema": {},
    "defaults": {}, "version": 1, "schema_hash": "00"} for name in ("ml_direction",
                                                                     "sma_crossover")]}


def call(name, **arguments):
    return {"role": "assistant", "content": "",
            "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


def answer(text):
    return {"role": "assistant", "content": text}


class FakeOllama:
    """Replies with the scripted messages in turn and records every request."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.payloads = []

    def __call__(self, request):
        self.payloads.append(json.loads(request.content))
        reply = self.replies.pop(0)
        if callable(reply):  # computed from what the model has been sent so far
            reply = reply(self)
        if isinstance(reply, httpx2.Response):
            return reply
        done_reason = reply.pop("done_reason", "stop")
        counts = reply.pop("counts", {})  # overrides Ollama's counters for this reply
        n = len(self.payloads)
        return httpx2.Response(200, json={"model": "qwen3:4b", "message": reply, "done": True,
                                          "done_reason": done_reason,
                                          "prompt_eval_count": 1000 + n, "eval_count": 20 + n,
                                          "eval_duration": 1_000_000 * n} | counts)

    def tool_messages(self, index=-1):
        return [m for m in self.payloads[index]["messages"] if m["role"] == "tool"]


def make_agent(ollama, toolbox, tmp_path, num_ctx=8192, **kwargs):
    llm = OllamaClient("http://ollama.test", "qwen3:4b", num_ctx=num_ctx,
                       transport=httpx2.MockTransport(ollama))
    return Agent(llm, toolbox, trace_dir=tmp_path / "traces", api_url="http://api.test",
                 **kwargs)


def trace_lines(run):
    return [json.loads(line) for line in run.trace_path.read_text().splitlines()]


BACKTEST = {"ticker": "SPY", "start": "2018-01-01", "end": "2020-04-21"}


def test_multi_tool_run(tmp_path, toolbox, service, rule_run, ml_run):
    service.routes["GET /strategies"] = STRATEGIES
    service.routes["POST /backtests"] = [
        {"id": JOB_ID, "status": "queued", "href": f"/backtests/{JOB_ID}"},
        {"id": JOB_2, "status": "queued", "href": f"/backtests/{JOB_2}"}]
    service.routes[f"GET /backtests/{JOB_ID}"] = rule_run.job()
    service.routes[f"GET /backtests/{JOB_2}"] = ml_run.job(id=JOB_2)
    service.routes[f"GET /backtests/{JOB_2}/series"] = ml_run.series()

    # The answer quotes the tools' numbers at the precision they returned.
    holder = {}

    def final(fake):
        rule, ml = (json.loads(m["content"]) for m in fake.tool_messages()[1:])
        holder.update(rule=rule, ml=ml)
        return answer(f"sma_crossover has the higher out-of-sample Sharpe: "
                      f"{rule['sharpe_out_of_sample']} vs {ml['sharpe_out_of_sample']} for "
                      f"ml_direction (from {ml['out_of_sample_from']}).")

    ollama = FakeOllama(call("list_strategies"),
                        call("run_backtest", strategy="sma_crossover", **BACKTEST),
                        call("run_backtest", strategy="ml_direction", **BACKTEST),
                        final)
    agent = make_agent(ollama, toolbox, tmp_path)
    run = agent.ask("Compare sma_crossover and ml_direction by out-of-sample Sharpe")

    assert run.stop_reason == "answered", run.error
    assert run.steps_used == 4
    assert str(holder["rule"]["sharpe_out_of_sample"]) in run.answer
    assert str(holder["ml"]["sharpe_out_of_sample"]) in run.answer
    assert holder["ml"]["sharpe_out_of_sample"] != holder["ml"]["sharpe_full_window"]
    assert run.unsupported_numbers == []
    # The system prompt and the five tools go with every call.
    for payload in ollama.payloads:
        assert payload["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
        assert len(payload["tools"]) == 5
    assert [m["tool_name"] for m in ollama.tool_messages()] == [
        "list_strategies", "run_backtest", "run_backtest"]

    lines = trace_lines(run)
    assert [line["type"] for line in lines] == [
        "start", "model", "tool", "model", "tool", "model", "tool", "model", "end"]
    assert lines[0]["question"].startswith("Compare")
    assert lines[0]["model"] == "qwen3:4b"
    models = [line for line in lines if line["type"] == "model"]
    assert [(m["prompt_eval_count"], m["eval_count"], m["eval_duration"]) for m in models] == [
        (1000 + n, 20 + n, 1_000_000 * n) for n in range(1, 5)]
    tools = [line for line in lines if line["type"] == "tool"]
    assert [t["tool"] for t in tools] == ["list_strategies", "run_backtest", "run_backtest"]
    assert tools[2]["args"]["strategy"] == "ml_direction"
    assert "out of sample" in tools[2]["result_summary"]
    assert all(t["error"] is None and isinstance(t["latency_ms"], int) for t in tools)
    end = lines[-1]
    assert end["answer"] == run.answer
    assert end["stop_reason"] == "answered"
    assert end["steps_used"] == 4
    assert end["total_latency_ms"] >= 0
    assert run.records == lines


def test_step_cap(tmp_path, toolbox, service):
    service.routes["GET /strategies"] = STRATEGIES
    service.routes["GET /models"] = {"models": []}
    # Alternating calls never repeat the one before, so only the cap stops it.
    ollama = FakeOllama(*[call("list_strategies" if i % 2 else "list_models")
                          for i in range(MAX_STEPS + 1)])
    run = make_agent(ollama, toolbox, tmp_path).ask("loop forever")

    assert run.stop_reason == "max_steps"
    assert run.answer is None
    assert run.steps_used == MAX_STEPS
    assert len(ollama.payloads) == MAX_STEPS
    assert trace_lines(run)[-1]["error"] == f"no answer after {MAX_STEPS} model calls"


@pytest.mark.parametrize("second", [
    {"version": 1, "other": 2},
    '{"other": 2, "version": 1}',  # same arguments as a JSON string, keys reordered
])
def test_repeat_guard(tmp_path, toolbox, service, second):
    service.routes["POST /predict"] = {}
    first = call("predict", version=1, other=2)
    repeat = {"role": "assistant", "content": "",
              "tool_calls": [{"function": {"name": "predict", "arguments": second}}]}
    ollama = FakeOllama(first, repeat, answer("unreached"))
    run = make_agent(ollama, toolbox, tmp_path).ask("predict")

    assert run.stop_reason == "repeated_call"
    assert run.answer is None
    assert run.steps_used == 2
    assert len(service.requests) == 0  # the first call failed validation; the repeat never ran
    last_tool = [line for line in trace_lines(run) if line["type"] == "tool"][-1]
    assert last_tool["error"].startswith("repeated call: predict")
    assert trace_lines(run)[-1]["stop_reason"] == "repeated_call"


def test_same_tool_with_new_arguments_is_not_a_repeat(tmp_path, toolbox, service):
    service.routes["GET /backtests/" + JOB_ID] = {"error": "unused"}
    ollama = FakeOllama(call("get_backtest", job_id="x"), call("get_backtest", job_id="y"),
                        answer("Both ids were invalid."))
    run = make_agent(ollama, toolbox, tmp_path).ask("get")
    assert run.stop_reason == "answered"


def test_recovers_from_bad_arguments(tmp_path, toolbox, service, rule_run):
    service.routes["POST /backtests"] = {"id": JOB_ID, "status": "queued",
                                         "href": f"/backtests/{JOB_ID}"}
    service.routes[f"GET /backtests/{JOB_ID}"] = rule_run.job()
    bad = call("run_backtest", strategy="sma_crossover", params={"short_window": "twenty"},
               **BACKTEST)
    good = call("run_backtest", strategy="sma_crossover", params={"short_window": 20},
                **BACKTEST)
    ollama = FakeOllama(bad, good, answer("Done."))
    run = make_agent(ollama, toolbox, tmp_path).ask("run it")

    assert run.stop_reason == "answered"
    # The error went back to the model as the tool result, and nothing was sent.
    [error_message] = ollama.tool_messages(1)
    assert "short_window: Input should be a valid integer" in \
        json.loads(error_message["content"])["error"]
    assert service.paths()[0] == "POST /backtests"
    assert service.body(0)["params"]["short_window"] == 20
    tools = [line for line in trace_lines(run) if line["type"] == "tool"]
    assert tools[0]["error"].startswith("invalid arguments")
    assert tools[1]["error"] is None


def test_model_error_is_traced(tmp_path, toolbox):
    ollama = FakeOllama(httpx2.Response(500, json={"error": "out of memory"}))
    run = make_agent(ollama, toolbox, tmp_path).ask("anything")
    assert run.stop_reason == "model_error"
    assert "out of memory" in run.error
    assert trace_lines(run)[-1]["stop_reason"] == "model_error"


def test_think_block_is_stripped_and_empty_reply_stops(tmp_path, toolbox):
    run = make_agent(FakeOllama(answer("<think>hmm</think>\nNo tool needed.")), toolbox,
                     tmp_path).ask("q")
    assert run.answer == "No tool needed."
    run = make_agent(FakeOllama(answer("<think>only thinking</think>")), toolbox,
                     tmp_path).ask("q")
    assert run.stop_reason == "empty_answer"


def test_reply_cut_off_at_num_predict_is_not_an_answer(tmp_path, toolbox):
    # What qwen3:4b (the thinking-only 2507 build) did live: reasoning
    # written into content until num_predict ran out, with no tool call.
    cut = answer("Okay, let's tackle this. First I should run_backtest for 2015-0")
    cut["done_reason"] = "length"
    run = make_agent(FakeOllama(cut), toolbox, tmp_path).ask("q")
    assert run.stop_reason == "truncated"
    assert run.answer is None
    lines = trace_lines(run)
    assert lines[1]["done_reason"] == "length"
    assert lines[-1]["stop_reason"] == "truncated"


def test_tool_call_completed_before_the_limit_still_runs(tmp_path, toolbox, service):
    service.routes["GET /models"] = {"models": []}
    first = call("list_models")
    first["done_reason"] = "length"
    run = make_agent(FakeOllama(first, answer("None registered.")), toolbox, tmp_path).ask("q")
    assert run.stop_reason == "answered"


def test_each_run_gets_its_own_trace_file(tmp_path, toolbox):
    agent = make_agent(FakeOllama(answer("a"), answer("b")), toolbox, tmp_path)
    first, second = agent.ask("1"), agent.ask("2")
    assert first.trace_path != second.trace_path
    assert sorted(p.name for p in (tmp_path / "traces").iterdir()) == sorted(
        [first.trace_path.name, second.trace_path.name])


def test_cacheable_prefix_is_byte_identical_across_calls_and_runs(tmp_path, toolbox, service):
    # Ollama reuses its cached prompt only up to the first differing byte,
    # so the system message, tools, options and keep_alive must not vary
    # between the calls of a run or between runs.
    service.routes["GET /strategies"] = STRATEGIES
    ollama = FakeOllama(call("list_strategies"), answer("Two strategies."),
                        call("list_models"), answer("No models."))
    service.routes["GET /models"] = {"models": []}
    agent = make_agent(ollama, toolbox, tmp_path)
    agent.ask("Which strategies?")
    agent.ask("Which models?")
    prefixes = {json.dumps([p["messages"][0], p["tools"], p["options"], p["keep_alive"],
                            p["think"]]) for p in ollama.payloads}
    assert len(ollama.payloads) == 4
    assert len(prefixes) == 1
    assert ollama.payloads[0]["keep_alive"] == "30m"


def test_trace_records_ollama_durations(tmp_path, toolbox):
    ollama = FakeOllama(answer("Hello.") | {"counts": {
        "prompt_eval_duration": 70_000_000, "load_duration": 5_000_000,
        "total_duration": 90_000_000}})
    run = make_agent(ollama, toolbox, tmp_path).ask("hi")
    [model] = [e for e in trace_lines(run) if e["type"] == "model"]
    assert (model["prompt_eval_duration"], model["load_duration"],
            model["total_duration"]) == (70_000_000, 5_000_000, 90_000_000)


def test_context_full_before_a_call_that_would_not_fit(tmp_path, toolbox, service):
    # num_ctx 1700 leaves 1188 prompt tokens after num_predict 512. After
    # call 2 the prompt is 1150 + 30 reply tokens; list_models' result
    # (~50 chars, 16 tokens at 3 chars/token) would make it 1196: too many.
    service.routes["GET /strategies"] = STRATEGIES
    service.routes["GET /models"] = {"models": []}
    ollama = FakeOllama(call("list_strategies"),
                        call("list_models") | {"counts": {"prompt_eval_count": 1150,
                                                          "eval_count": 30}},
                        answer("never sent"))
    run = make_agent(ollama, toolbox, tmp_path, num_ctx=1700).ask("q")
    note = len(json.dumps(toolbox.call("list_models", {}).result))
    assert 1180 + note // 3 > 1188 >= 1180
    assert run.stop_reason == "context_full", run.error
    assert run.answer is None
    assert len(ollama.payloads) == 2           # the third call was never made
    assert "num_ctx=1700" in run.error
    assert trace_lines(run)[-1]["stop_reason"] == "context_full"


def test_a_prompt_that_shrinks_is_not_context_full(tmp_path, toolbox, service):
    # Llama 3.2's template renders the tool schemas only in a trailing user
    # message, so once a tool result follows it the prompt is shorter
    # (700 -> 607 tokens in the E2 run). That is not dropped messages.
    service.routes["GET /strategies"] = STRATEGIES
    ollama = FakeOllama(call("list_strategies") | {"counts": {"prompt_eval_count": 700}},
                        answer("ml_direction and sma_crossover.")
                        | {"counts": {"prompt_eval_count": 607}})
    run = make_agent(ollama, toolbox, tmp_path).ask("Which strategies?")
    assert run.stop_reason == "answered", run.error
    assert run.answer == "ml_direction and sma_crossover."


def test_room_left_is_not_context_full(tmp_path, toolbox, service):
    service.routes["GET /strategies"] = STRATEGIES
    ollama = FakeOllama(call("list_strategies"), answer("Two strategies."))
    run = make_agent(ollama, toolbox, tmp_path, num_ctx=2048).ask("q")
    assert run.stop_reason == "answered"


def test_max_steps_bounds(tmp_path, toolbox):
    with pytest.raises(ValueError, match="max_steps"):
        make_agent(FakeOllama(), toolbox, tmp_path, max_steps=MAX_STEPS + 1)


# ---- unsupported_numbers ----

SOURCE = json.dumps({"sharpe_out_of_sample": 0.8123, "cagr": 0.07456, "n_days": 2516,
                     "out_of_sample_from": "2022-01-03", "ci": [-0.12, 1.5]})


@pytest.mark.parametrize(("text", "missing"), [
    ("Sharpe 0.8123, or 0.81, or 0.8.", []),
    ("CAGR 7.46% (7.5%) over 2516 days, 2,516 days.", []),
    ("Out of sample from 2022-01-03; CI -0.12 to 1.5.", []),
    ("Step 3 of 8.", []),                              # small integers are ignored
    ("Since 2015.", []),                               # in the question
    ("Sharpe 0.92 and CAGR 9.1%.", ["0.92", "9.1%"]),
    ("From 2021-06-01.", ["2021-06-01"]),
    ("It made 42 trades.", ["42"]),
])
def test_unsupported_numbers(text, missing):
    assert unsupported_numbers(text, ["Compare since 2015", SOURCE]) == missing


# ---- the CLI ----

@pytest.fixture
def wire_cli(monkeypatch, tmp_path, service):
    def wire(ollama):
        monkeypatch.setenv("QBT_AGENT_TRACE_DIR", str(tmp_path / "traces"))
        monkeypatch.setattr(cli, "OllamaClient", partial(
            OllamaClient, transport=httpx2.MockTransport(ollama)))
        monkeypatch.setattr(cli, "ApiClient", partial(
            ApiClient, transport=httpx2.MockTransport(service)))
    return wire


def test_cli_ask(wire_cli, service, capsys, tmp_path):
    service.routes["GET /models"] = {"models": []}
    ollama = FakeOllama(call("list_models"), answer("No model is registered."))
    wire_cli(ollama)
    assert cli.main(["ask", "Which models are there?", "--model", "llama3.2:3b"]) == 0
    out = capsys.readouterr().out
    assert "[1] model" in out and "list_models({})" in out and "0 models" in out
    assert "No model is registered." in out
    assert "stop: answered; steps: 2" in out
    assert ollama.payloads[0]["model"] == "llama3.2:3b"
    assert len(list((tmp_path / "traces").iterdir())) == 1


def test_cli_json_and_failure_exit(wire_cli, capsys):
    wire_cli(FakeOllama(httpx2.Response(500, json={"error": "boom"})))
    assert cli.main(["ask", "q", "--json"]) == 1
    printed = json.loads(capsys.readouterr().out)
    assert printed["stop_reason"] == "model_error"
    assert printed["trace"][0]["type"] == "start"


@pytest.mark.parametrize("argv", [["ask", "q", "--max-steps", "9"], ["ask", "  "], []])
def test_cli_bad_arguments(argv):
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2


# ---- ranking ----

def bt(strategy, sharpe, **overrides):
    return {"status": "succeeded", "strategy": strategy, "params": {}, "ticker": "SPY",
            "start": "2015-01-01", "end_exclusive": "2025-01-01", "cost_bps": 5.0,
            "sharpe_out_of_sample": sharpe, "out_of_sample_from": "2015-01-01"} | overrides


def test_rank_backtests():
    a, b, c = bt("momentum", 0.83), bt("ml_direction", 0.62), bt("sma_crossover", 0.69)
    assert rank_backtests(a, [a]) is None
    ranking = rank_backtests(c, [a, b, c])
    assert [(e["rank"], e["strategy"]) for e in ranking["ranking_by_sharpe_out_of_sample"]] == [
        (1, "momentum"), (2, "sma_crossover"), (3, "ml_direction")]
    assert ranking["highest_sharpe_out_of_sample"] == "momentum"
    # Only the latest result's ticker, window and cost are ranked together.
    other = bt("mean_reversion", 2.0, start="2010-01-01")
    assert rank_backtests(other, [a, b, other]) is None
    assert rank_backtests(b, [a, b, other])["highest_sharpe_out_of_sample"] == "momentum"
    # The same strategy and params twice count once.
    assert rank_backtests(a, [a, a]) is None


def test_rank_backtests_ties_variants_and_nulls():
    a, b = bt("momentum", 0.5), bt("sma_crossover", 0.5)
    ranking = rank_backtests(b, [a, b])
    assert [e["rank"] for e in ranking["ranking_by_sharpe_out_of_sample"]] == [1, 1]
    assert ranking["highest_sharpe_out_of_sample"] == ["momentum", "sma_crossover"]
    # Two parameter sets of one strategy: the entries say which is which.
    long = bt("momentum", 0.9, params={"lookback": 60})
    entries = rank_backtests(long, [a, long])["ranking_by_sharpe_out_of_sample"]
    assert entries[0]["params"] == {"lookback": 60} and entries[1]["params"] == {}
    # A learning strategy with no out-of-sample days is listed, not ranked.
    ml = bt("ml_direction", None, out_of_sample_from=None)
    ranking = rank_backtests(ml, [a, b, ml])
    assert ranking["not_ranked"]["strategies"] == ["ml_direction"]
    assert len(ranking["ranking_by_sharpe_out_of_sample"]) == 2


def test_second_backtest_result_carries_the_ranking(tmp_path, toolbox, service, rule_run,
                                                    ml_run):
    service.routes["POST /backtests"] = [
        {"id": JOB_ID, "status": "queued", "href": f"/backtests/{JOB_ID}"},
        {"id": JOB_2, "status": "queued", "href": f"/backtests/{JOB_2}"}]
    service.routes[f"GET /backtests/{JOB_ID}"] = rule_run.job()
    service.routes[f"GET /backtests/{JOB_2}"] = ml_run.job(id=JOB_2)
    service.routes[f"GET /backtests/{JOB_2}/series"] = ml_run.series()
    ollama = FakeOllama(call("run_backtest", strategy="sma_crossover", **BACKTEST),
                        call("run_backtest", strategy="ml_direction", **BACKTEST),
                        answer("Done."))
    run = make_agent(ollama, toolbox, tmp_path).ask("Which is higher?")
    first, second = (json.loads(m["content"]) for m in ollama.tool_messages())
    assert "ranking_by_sharpe_out_of_sample" not in first
    ranked = second["ranking_by_sharpe_out_of_sample"]
    assert {e["strategy"] for e in ranked} == {"sma_crossover", "ml_direction"}
    best = max((first, second), key=lambda r: r["sharpe_out_of_sample"])
    assert second["highest_sharpe_out_of_sample"] == best["strategy"]
    tools = [e for e in trace_lines(run) if e["type"] == "tool"]
    assert (tools[0]["ranking"], tools[1]["ranking"]) == (None, best["strategy"])


def test_prompt_rules_for_forecasts_and_rankings():
    assert "Any question about a forecast or prediction needs predict" in SYSTEM_PROMPT
    assert "highest_sharpe_out_of_sample" in SYSTEM_PROMPT


# ---- grounding guard ----

TEXT_CALL = 'I will fix it: {"name": "list_strategies", "parameters": {}}'


def test_guard_turns_a_text_tool_call_into_a_real_one(tmp_path, toolbox, service):
    service.routes["GET /strategies"] = STRATEGIES
    ollama = FakeOllama(answer(TEXT_CALL), call("list_strategies"),
                        answer("ml_direction and sma_crossover."))
    run = make_agent(ollama, toolbox, tmp_path).ask("Which strategies?")
    assert run.stop_reason == "answered"
    assert run.guard_triggers == [{"step": 1, "reason": "tool_call_as_text", "numbers": []}]
    # The corrective message followed the model's text reply.
    sent = ollama.payloads[1]["messages"]
    assert sent[-2] == {"role": "assistant", "content": TEXT_CALL}
    assert sent[-1]["role"] == "user" and "Make a real tool call" in sent[-1]["content"]
    lines = trace_lines(run)
    assert [e for e in lines if e["type"] == "guard"] == [
        {"type": "guard", "step": 1, "reason": "tool_call_as_text", "numbers": []}]
    assert lines[-1]["guard_triggers"] == run.guard_triggers


def test_guard_retries_only_once(tmp_path, toolbox):
    ollama = FakeOllama(answer(TEXT_CALL), answer(TEXT_CALL))
    run = make_agent(ollama, toolbox, tmp_path).ask("Which strategies?")
    assert run.stop_reason == "tool_call_as_text"
    assert run.answer is None
    assert len(run.guard_triggers) == 1 and len(ollama.payloads) == 2


def test_guard_names_unsupported_numbers(tmp_path, toolbox, service):
    service.routes["GET /models"] = {"models": []}
    ollama = FakeOllama(call("list_models"), answer("Its accuracy is 0.91 and 0.88."),
                        answer("No model is registered."))
    run = make_agent(ollama, toolbox, tmp_path).ask("How accurate is the model?")
    assert run.stop_reason == "answered" and run.answer == "No model is registered."
    assert run.unsupported_numbers == []
    assert run.guard_triggers == [{"step": 2, "reason": "unsupported_numbers",
                                   "numbers": ["0.91", "0.88"]}]
    corrective = ollama.payloads[2]["messages"][-1]["content"]
    assert "0.91, 0.88" in corrective


def test_guard_accepts_a_retry_that_still_has_unsupported_numbers(tmp_path, toolbox):
    ollama = FakeOllama(answer("About 0.91."), answer("Still about 0.91."))
    run = make_agent(ollama, toolbox, tmp_path).ask("q")
    assert run.stop_reason == "answered" and run.answer == "Still about 0.91."
    assert run.unsupported_numbers == ["0.91"]
    assert len(run.guard_triggers) == 1


def test_guard_needs_a_step_left(tmp_path, toolbox):
    run = make_agent(FakeOllama(answer("About 0.91.")), toolbox, tmp_path,
                     max_steps=1).ask("q")
    assert run.stop_reason == "answered" and run.guard_triggers == []
    assert run.unsupported_numbers == ["0.91"]
