"""
Latency benchmark for the research agent (qbt_agent): asks five fixed
questions through the real agent loop, local Ollama and the running
backtest service, and records every model call's timings as Ollama
reports them.

    python scripts/agent_latency.py run --label before-warm --runs 2 --warm
    python scripts/agent_latency.py run --label before-cold --runs 2 --cold
    python scripts/agent_latency.py tokens --label after
    python scripts/agent_latency.py report

Results are merged into results/agent/latency.json under the label, one
label per configuration, so before and after are measured by the same
script on the same questions. The script only uses the package's public
pieces (Agent, Toolbox, OllamaClient), and reads Ollama's timings from the
raw HTTP replies, so it runs unchanged against the code before and after
the E1 latency changes.

Modes:
  --cold  unload the model before every run (what a user gets after
          Ollama's keep_alive has expired): the first call pays the load
          and reads the whole prompt.
  --warm  one throwaway call before the first run loads the model and
          caches the system prompt + tool schemas, as a long-lived agent
          process would have them.

Ollama's prompt_eval_count is the whole prompt, cached prefix included;
prompt_eval_duration is the time spent reading the uncached part. Both
are recorded. Each question also gets a deterministic correctness check
(tools called and the expected names/numbers in the answer), so a faster
configuration that answers worse is visible.

`tokens` measures prompt sizes without the cache: a nonce at the start of
the system message makes Ollama read the whole prompt, and
prompt_eval_count of a one-token reply is then the prompt's size.
"""

import argparse
import json
import statistics
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx2

from qbt_agent import agent as agent_module
from qbt_agent.agent import Agent
from qbt_agent.api_client import ApiClient
from qbt_agent.ollama import OllamaClient
from qbt_agent.settings import AgentSettings
from qbt_agent.tools import Toolbox, ToolOutcome
from qbt_service.models import SERVED_STRATEGIES

OUT = Path("results/agent/latency.json")
NS_PER_MS = 1_000_000


# ---- the five questions and their checks ----

def mentions(answer: str, value: float | None) -> bool:
    """`value` appears in `answer` at the precision quoted (2+ decimals), or as a percent."""
    if value is None:
        return False
    for token in agent_module._NUMBER.findall(agent_module._DATE.sub(" ", answer)):
        bare = token.rstrip("%").replace(",", "").lstrip("-")
        decimals = len(bare.split(".")[1]) if "." in bare else 0
        quoted = float(bare)
        if token.endswith("%"):
            if decimals >= 1 and round(abs(value) * 100, decimals) == quoted:
                return True
        elif decimals >= 2 and round(abs(value), decimals) == quoted:
            return True
    return False


def _backtests(results: list[tuple[str, dict, dict]]) -> dict[str, dict]:
    """Succeeded backtest results by strategy (the last one wins)."""
    return {r["strategy"]: r for name, _, r in results
            if name in ("run_backtest", "get_backtest") and r.get("status") == "succeeded"}


def check_lookup(answer: str, results: list) -> list[str]:
    missing = [s for s in SERVED_STRATEGIES if s not in answer]
    return [f"answer lacks strategy {s}" for s in missing]


def _check_args(results: list, strategy: str, start: str, end: str) -> list[str]:
    for name, args, _ in results:
        if (name == "run_backtest" and args.get("strategy") == strategy
                and args.get("start") == start and args.get("end") == end):
            return []
    return [f"no run_backtest({strategy}, {start}, {end})"]


def check_single(answer: str, results: list) -> list[str]:
    problems = _check_args(results, "sma_crossover", "2015-01-01", "2025-01-01")
    job = _backtests(results).get("sma_crossover")
    if job is None:
        return problems + ["no succeeded sma_crossover backtest"]
    if not mentions(answer, job["max_drawdown"]):
        problems.append(f"answer lacks max_drawdown {job['max_drawdown']}")
    return problems


def _check_winner(answer: str, results: list, a: str, b: str, start: str, end: str,
                  extra: str | None = None) -> list[str]:
    problems = _check_args(results, a, start, end) + _check_args(results, b, start, end)
    jobs = _backtests(results)
    if a not in jobs or b not in jobs:
        return problems + ["missing a succeeded backtest"]
    sa, sb = jobs[a]["sharpe_out_of_sample"], jobs[b]["sharpe_out_of_sample"]
    winner = a if sa > sb else b
    if winner.casefold() not in answer.casefold():
        problems.append(f"answer does not name the winner {winner}")
    for strategy, value in ((a, sa), (b, sb)):
        if not mentions(answer, value):
            problems.append(f"answer lacks {strategy}'s out-of-sample Sharpe {value}")
    if extra and not mentions(answer, jobs[winner][extra]):
        problems.append(f"answer lacks {winner}'s {extra} {jobs[winner][extra]}")
    return problems


def check_compare(answer: str, results: list) -> list[str]:
    return _check_winner(answer, results, "momentum", "ml_direction", "2015-01-01",
                         "2025-01-01")


def check_predict(answer: str, results: list) -> list[str]:
    predictions = [r for name, _, r in results if name == "predict" and "prediction" in r]
    if not predictions:
        return ["no successful predict call"]
    p = predictions[-1]
    problems = []
    if p["prediction"].casefold() not in answer.casefold():
        problems.append(f"answer lacks the prediction {p['prediction']!r}")
    if p["as_of"] not in answer:
        problems.append(f"answer lacks the as-of date {p['as_of']}")
    return problems


def check_multi(answer: str, results: list) -> list[str]:
    return _check_winner(answer, results, "mean_reversion", "sma_crossover", "2010-01-01",
                         "2020-01-01", extra="max_drawdown")


QUESTIONS: list[tuple[str, str, Callable[[str, list], list[str]]]] = [
    ("lookup", "Which strategies can the backtest service run?", check_lookup),
    ("single", "What was the max drawdown of sma_crossover on SPY from 2015-01-01 to "
               "2025-01-01?", check_single),
    ("compare", "Compare momentum and ml_direction since 2015 by out-of-sample Sharpe.",
     check_compare),
    ("predict", "What does the latest registered model predict for next month, and as of "
                "which date?", check_predict),
    ("multi", "Which of mean_reversion and sma_crossover had the higher out-of-sample Sharpe "
              "on SPY from 2010-01-01 to 2020-01-01, and what was that strategy's max "
              "drawdown?", check_multi),
]


# ---- instrumentation ----

class RecordingTransport(httpx2.BaseTransport):
    """Passes requests to Ollama and keeps each /api/chat reply's counters."""

    def __init__(self) -> None:
        self.inner = httpx2.HTTPTransport()
        self.calls: list[dict[str, Any]] = []
        self.prefixes: set[str] = set()

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        started = time.perf_counter()
        response = self.inner.handle_request(request)
        response.read()
        wall_ms = round((time.perf_counter() - started) * 1000)
        if request.url.path == "/api/chat":
            payload = json.loads(request.content)
            # The prefix Ollama can cache: the system message and the tools.
            self.prefixes.add(json.dumps([payload["messages"][0], payload.get("tools"),
                                          payload.get("options"), payload.get("keep_alive")]))
            body = json.loads(response.content)
            self.calls.append({
                "wall_ms": wall_ms,
                "prompt_eval_count": body.get("prompt_eval_count"),
                "prompt_eval_ms": _ms(body.get("prompt_eval_duration")),
                "eval_count": body.get("eval_count"),
                "eval_ms": _ms(body.get("eval_duration")),
                "load_ms": _ms(body.get("load_duration")),
                "total_ms": _ms(body.get("total_duration")),
                "done_reason": body.get("done_reason"),
            })
        return response

    def close(self) -> None:
        self.inner.close()


def _ms(ns: int | None) -> int | None:
    return None if ns is None else round(ns / NS_PER_MS)


class RecordingToolbox(Toolbox):
    """Keeps each call's full result, which the trace only summarizes."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.results: list[tuple[str, dict, dict]] = []

    def call(self, name: str, arguments: Any) -> ToolOutcome:
        outcome = super().call(name, arguments)
        args = arguments if isinstance(arguments, dict) else {}
        self.results.append((name, args, outcome.result))
        return outcome


# ---- Ollama housekeeping ----

def ollama_version(url: str) -> str:
    return httpx2.get(f"{url}/api/version", timeout=10).json()["version"]


def unload(url: str, model: str) -> None:
    httpx2.post(f"{url}/api/generate", json={"model": model, "keep_alive": 0}, timeout=60)
    for _ in range(60):
        loaded = httpx2.get(f"{url}/api/ps", timeout=10).json().get("models", [])
        if not any(m.get("name") == model or m.get("model") == model for m in loaded):
            return
        time.sleep(1)
    raise RuntimeError(f"{model} still loaded after 60 s")


def throwaway_call(llm: OllamaClient) -> dict[str, Any]:
    """One real agent-shaped call (system prompt + tools) to load the model and cache the prefix."""
    started = time.perf_counter()
    llm.chat([{"role": "system", "content": agent_module.SYSTEM_PROMPT},
              {"role": "user", "content": "Reply with the word ready."}], Toolbox.schemas())
    return {"wall_ms": round((time.perf_counter() - started) * 1000)}


# Read once at start: the code under test is what was imported then.
_HEAD = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                       text=True, check=False).stdout.strip()
_DIRTY = bool(subprocess.run(["git", "status", "--porcelain", "src/qbt_agent"],
                             capture_output=True, text=True, check=False).stdout.strip())


def git_commit() -> str:
    """HEAD, and whether the qbt_agent that was imported had uncommitted changes."""
    if not Path(agent_module.__file__).resolve().is_relative_to(Path("src").resolve()):
        return f"{_HEAD} (qbt_agent as committed, from a copy at {_HEAD})"
    return _HEAD + (" + uncommitted src/qbt_agent changes" if _DIRTY else "")


# ---- summaries ----

def spread(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "p50": None, "min": None, "max": None}
    return {"n": len(values), "p50": round(statistics.median(values)),
            "min": round(min(values)), "max": round(max(values))}


def summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    calls = [c for r in runs for c in r["calls"]]
    # Load time is what keep_alive saves; it is reported apart from the rest.
    loads = [c["load_ms"] for c in calls if c["load_ms"] and c["load_ms"] > 1000]
    return {
        "wall_ms": spread([r["wall_ms"] for r in runs]),
        "wall_ms_by_question": {q: spread([r["wall_ms"] for r in runs if r["question_id"] == q])
                                for q, _, _ in QUESTIONS},
        "model_calls_per_run": spread([len(r["calls"]) for r in runs]),
        "per_call": {
            "prompt_eval_ms": spread([c["prompt_eval_ms"] for c in calls
                                      if c["prompt_eval_ms"] is not None]),
            "eval_ms": spread([c["eval_ms"] for c in calls if c["eval_ms"] is not None]),
            "prompt_eval_count": spread([c["prompt_eval_count"] for c in calls
                                         if c["prompt_eval_count"] is not None]),
            "eval_count": spread([c["eval_count"] for c in calls
                                  if c["eval_count"] is not None]),
        },
        "max_prompt_tokens": max((c["prompt_eval_count"] or 0) + (c["eval_count"] or 0)
                                 for c in calls) if calls else None,
        "cold_load_ms": spread(loads),
        "checks_passed": sum(1 for r in runs if not r["problems"]),
        "runs": len(runs),
    }


def merge(label: str, block: dict[str, Any]) -> None:
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    data.setdefault("configs", {})[label] = block
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=2) + "\n")


# ---- commands ----

def run(args: argparse.Namespace) -> int:
    settings = AgentSettings.from_env()
    num_ctx = args.num_ctx or settings.num_ctx
    selected = [q for q in QUESTIONS if not args.questions or q[0] in args.questions]
    transport = RecordingTransport()
    llm = OllamaClient(settings.ollama_url, settings.model,
                       timeout=settings.ollama_timeout_seconds, num_ctx=num_ctx,
                       transport=transport)
    api = ApiClient(settings.api_url)
    tools = RecordingToolbox(api, backtest_timeout_seconds=settings.backtest_timeout_seconds,
                             poll_seconds=settings.poll_seconds)
    trace_dir = Path(settings.trace_dir) / "latency" / args.label
    agent = Agent(llm, tools, trace_dir=trace_dir, api_url=settings.api_url)
    warmup = None
    if args.warm:
        unload(settings.ollama_url, settings.model)
        warmup = throwaway_call(llm) | transport.calls[-1]
        transport.calls.clear()

    runs = []
    try:
        for index in range(1, args.runs + 1):
            for qid, question, check in selected:
                if args.cold:
                    unload(settings.ollama_url, settings.model)
                transport.calls.clear()
                tools.results.clear()
                started = time.perf_counter()
                result = agent.ask(question)
                wall_ms = round((time.perf_counter() - started) * 1000)
                problems = (check(result.answer, tools.results) if result.answer is not None
                            else [f"no answer: {result.stop_reason}"])
                runs.append({
                    "question_id": qid, "run": index, "wall_ms": wall_ms,
                    "stop_reason": result.stop_reason, "steps": result.steps_used,
                    "tools": [name for name, _, _ in tools.results],
                    "calls": list(transport.calls), "problems": problems,
                    "unsupported_numbers": result.unsupported_numbers,
                    "answer": result.answer,
                    "tool_results": tools.results[:],
                })
                print(f"[{args.label}] run {index} {qid}: {wall_ms / 1000:.1f} s, "
                      f"{result.stop_reason}, {len(transport.calls)} calls, "
                      f"{problems or 'ok'}", flush=True)
    finally:
        llm.close()
        api.close()

    merge(args.label, {
        "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "model": settings.model,
        "ollama_version": ollama_version(settings.ollama_url),
        "mode": "cold" if args.cold else "warm" if args.warm else "as-is",
        "num_ctx": num_ctx,
        "keep_alive_sent": sorted({json.loads(p)[3] for p in transport.prefixes},
                                  key=str),
        "distinct_cacheable_prefixes": len(transport.prefixes),
        "warmup": warmup,
        "summary": summarize(runs),
        "runs": runs,
    })
    print(json.dumps(summarize(runs)["wall_ms"]))
    return 0


def tokens(args: argparse.Namespace) -> int:
    """Uncached prompt sizes: system + tools, and the list_strategies result."""
    settings = AgentSettings.from_env()
    client = httpx2.Client(base_url=settings.ollama_url, timeout=settings.ollama_timeout_seconds)
    api = ApiClient(settings.api_url)
    toolbox = Toolbox(api)
    strategies = json.dumps(toolbox.call("list_strategies", {}).result, default=str)
    api.close()
    num_ctx = args.num_ctx or settings.num_ctx

    def count(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> int:
        nonce = f"[{uuid.uuid4().hex[:8]}] "
        first = dict(messages[0], content=nonce + messages[0]["content"])
        body = client.post("/api/chat", json={
            "model": settings.model, "messages": [first, *messages[1:]],
            "tools": tools or [], "stream": False, "think": False,
            "options": {"num_predict": 1, "temperature": 0, "num_ctx": num_ctx},
        }).json()
        return int(body["prompt_eval_count"])

    system = {"role": "system", "content": agent_module.SYSTEM_PROMPT}
    user = {"role": "user", "content": "Which strategies can the backtest service run?"}
    call = {"role": "assistant", "content": "", "tool_calls": [
        {"function": {"name": "list_strategies", "arguments": {}}}]}
    result = {"role": "tool", "tool_name": "list_strategies", "content": strategies}
    schemas = Toolbox.schemas()
    bare = count([system, user], None)
    with_tools = count([system, user], schemas)
    with_result = count([system, user, call, result], schemas)
    without_result = count([system, user, call,
                            {"role": "tool", "tool_name": "list_strategies", "content": "{}"}],
                           schemas)
    client.close()
    block = {
        "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "model": settings.model,
        "system_and_question_tokens": bare,
        "tool_schema_tokens": with_tools - bare,
        "first_call_prompt_tokens": with_tools,
        "list_strategies_result_tokens": with_result - without_result,
        "list_strategies_result_chars": len(strategies),
        "tool_schema_chars": len(json.dumps(schemas)),
    }
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    data.setdefault("prompt_tokens", {})[args.label] = block
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(block, indent=2))
    return 0


def report(args: argparse.Namespace) -> int:
    """The headline: warm before vs warm after, with cold load and token counts apart."""
    data = json.loads(OUT.read_text())
    configs = data["configs"]
    before, after = configs[args.before]["summary"], configs[args.after]["summary"]

    def pair(get: Callable[[dict[str, Any]], Any]) -> dict[str, Any]:
        return {"before": get(before), "after": get(after)}

    headline: dict[str, Any] = {
        "compared": f"{args.before} vs {args.after} (both warm: model loaded and the system "
                    f"prompt + tools cached before the first question)",
        "wall_ms": pair(lambda x: x["wall_ms"]),
        "wall_ms_by_question": {q: pair(lambda x, q=q: x["wall_ms_by_question"][q])
                                for q, _, _ in QUESTIONS},
        "per_call_prompt_eval_ms": pair(lambda x: x["per_call"]["prompt_eval_ms"]),
        "per_call_eval_ms": pair(lambda x: x["per_call"]["eval_ms"]),
        "per_call_prompt_tokens": pair(lambda x: x["per_call"]["prompt_eval_count"]),
        "max_prompt_tokens": pair(lambda x: x["max_prompt_tokens"]),
        "checks_passed": pair(lambda x: f"{x['checks_passed']}/{x['runs']}"),
    }
    if args.cold in configs:
        cold = configs[args.cold]["summary"]
        headline["cold_before"] = {
            "note": "Model unloaded before every run (Ollama's default keep_alive is 5 "
                    "minutes). keep_alive 30m avoids this between questions.",
            "wall_ms": cold["wall_ms"], "load_ms": cold["cold_load_ms"],
            "first_call_prompt_eval_ms": spread([r["calls"][0]["prompt_eval_ms"]
                                                 for r in configs[args.cold]["runs"]
                                                 if r["calls"]]),
        }
    tokens = data.get("prompt_tokens", {})
    if args.before_tokens in tokens and args.after_tokens in tokens:
        bt, at = tokens[args.before_tokens], tokens[args.after_tokens]
        headline["prompt_tokens"] = {
            key: {"before": bt[key], "after": at[key]}
            for key in ("tool_schema_tokens", "first_call_prompt_tokens",
                        "list_strategies_result_tokens")}
    ctx = {label: configs[label]["summary"] for label in args.ctx if label in configs}
    if ctx:
        headline["num_ctx_check"] = {
            label: {"num_ctx": configs[label]["num_ctx"], "wall_ms": c["wall_ms"],
                    "checks_passed": f"{c['checks_passed']}/{c['runs']}",
                    "max_prompt_tokens": c["max_prompt_tokens"],
                    "stops": sorted({r["stop_reason"] for r in configs[label]["runs"]}),
                    "tools": {r["question_id"]: r["tools"] for r in configs[label]["runs"]}}
            for label, c in ctx.items()}
    data["headline"] = headline
    OUT.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(headline, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    r = commands.add_parser("run", help="ask the questions and record timings")
    r.add_argument("--label", required=True)
    r.add_argument("--runs", type=int, default=2)
    r.add_argument("--num-ctx", type=int)
    r.add_argument("--questions", nargs="*", help="question ids (default: all five)")
    mode = r.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cold", action="store_true")
    mode.add_argument("--warm", action="store_true")
    t = commands.add_parser("tokens", help="measure uncached prompt sizes")
    t.add_argument("--label", required=True)
    t.add_argument("--num-ctx", type=int)
    p = commands.add_parser("report", help="write the before/after headline")
    p.add_argument("--before", default="before-warm")
    p.add_argument("--after", default="after-warm")
    p.add_argument("--cold", default="before-cold")
    p.add_argument("--before-tokens", default="before")
    p.add_argument("--after-tokens", default="after")
    p.add_argument("--ctx", nargs="*", default=["ctx-4096", "ctx-8192"])
    args = parser.parse_args(argv)
    commands_by_name = {"run": run, "tokens": tokens, "report": report}
    return commands_by_name[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
