"""
The agent loop: a local model answers a question by calling the tools in
qbt_agent.tools until it replies without a tool call.

A step is one model call. The loop stops when the model answers, after
MAX_STEPS calls, when it repeats the previous tool call with the same
arguments (a small model that does this is stuck, and running the call
again would return the same result), when a reply is cut off at
num_predict without a tool call ("truncated"), when the conversation no
longer fits the model's context window ("context_full", below), or when
Ollama fails. It never makes up an answer: on any stop but "answered",
`answer` is None.

Two things are done in code rather than left to the model:

- Ranking. After each succeeded backtest, if this run has backtested two
  or more strategies on the same ticker, window and cost, the result
  the model reads next carries them ranked by sharpe_out_of_sample
  (rank_backtests), so it never has to decide which number is larger.
- The grounding guard. Before a reply without a tool call is accepted
  as the answer, it is checked: a tool call written as text, or numbers
  found in no tool result (unsupported_numbers). On the first such
  reply in a run, one corrective message goes back and the model gets
  one retry; the trigger is traced. If the retry is again a tool call
  written as text the run stops ("tool_call_as_text"); if it again has
  unsupported numbers it is accepted and they are recorded as usual.

Ollama does not fail when a prompt outgrows num_ctx: it silently drops
the oldest messages, so the model would answer without some of its tool
results. The loop stops first: before a call, when the previous prompt
plus its reply plus the new tool results (at a conservative
CHARS_PER_TOKEN) would leave less than num_predict tokens of room.
A prompt that shrinks between calls is not taken as a sign of dropped
messages: some chat templates (Llama 3.2's) render the tool schemas only
in a trailing user message, so the prompt legitimately shrinks once a
tool result follows it.

Every run is traced to its own JSONL file, written as it goes so a run
that dies part way still leaves its steps:

    {"type": "start", run_id, started_at, question, model, api_url, max_steps}
    {"type": "model", step, latency_ms, tool_calls, done_reason, prompt_eval_count,
                      eval_count, eval_duration, prompt_eval_duration, load_duration,
                      total_duration (durations in ns), content}       per model call
    {"type": "tool",  step, tool, args, result_summary, latency_ms, error, ranking}
    {"type": "guard", step, reason ("tool_call_as_text" | "unsupported_numbers"), numbers}
    {"type": "end",   answer, stop_reason, error, steps_used, total_latency_ms,
                      unsupported_numbers, guard_triggers}

`unsupported_numbers` lists numbers in the answer that appear in neither
the question nor any tool result (allowing for rounding and percent
form). It is a check on the "never guess numbers" rule, not a filter.
"""

import contextlib
import json
import re
import time
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from qbt_agent.ollama import OPTIONS, OllamaClient, OllamaError
from qbt_agent.tools import TOOL_SPECS, Toolbox

MAX_STEPS = 8

SYSTEM_PROMPT = """\
You answer questions about trading-strategy backtests and monthly prediction models \
by calling tools on a backtest service.

Rules:
- Every number in your answer must be copied from a tool result in this conversation. \
Never estimate, recall or calculate a number yourself. If the tools can't give it, say so.
- Call list_strategies when you need strategy names or parameters. Put into \
run_backtest's params only the parameter values the question states, by name; leave \
params out when it states none, so the defaults apply.
- run_backtest dates are YYYY-MM-DD; start is inclusive, end is exclusive. If the question \
gives no ticker, use SPY. If it gives no end date, use 2025-01-01. "Since 2015" means \
start 2015-01-01.
- To compare strategies, run each with the same ticker, dates and cost_bps. The last \
result then has ranking_by_sharpe_out_of_sample: take the winner from \
highest_sharpe_out_of_sample and never decide yourself which number is larger.
- Any question about a forecast or prediction needs predict. list_models only describes \
models: its target_description says what a model predicts, it is not a forecast.
- Out-of-sample Sharpe means the sharpe_out_of_sample field, never sharpe_full_window. \
For a strategy that learns from history it covers only the days after its training \
period, so read sharpe_out_of_sample_basis and say which window each number covers.
- If a tool returns an error, fix the arguments and call it again, or explain the error.
- Never call the same tool with the same arguments twice.
- Answer in a few sentences: the conclusion, the numbers, the ticker and the windows."""

STOP_REASONS = ("answered", "max_steps", "repeated_call", "model_error", "empty_answer",
                "truncated", "context_full", "tool_call_as_text")

# A tool call written into the reply's text instead of made: {"name": "<a tool>", ...}.
_TEXT_CALL = re.compile(r'\{\s*"name"\s*:\s*"(' + "|".join(map(re.escape, TOOL_SPECS)) + r')"')
GUARD_TEXT_CALL = ("Your reply wrote a tool call as text instead of calling the tool. Make "
                   "a real tool call, or answer the question.")
GUARD_NUMBERS = ("These numbers in your answer are not in any tool result: {numbers}. Every "
                 "number must be copied from a tool result. Answer again using only numbers "
                 "from the tool results, or call a tool to get the number you need.")
RANKED_BY = "sharpe_out_of_sample"

# Characters per token used to estimate the tokens of new tool results.
# Their JSON measured 3.45 with qwen3's tokenizer; 3 over-counts, so the
# check stops a little early rather than late.
CHARS_PER_TOKEN = 3

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:,\d{3})*(?:\.\d+)?%?")
# In tool results (JSON) a comma separates values, never thousands.
_JSON_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:[eE]-?\d+)?")
# Bare integers this small are list markers, counts and step numbers far
# more often than quoted results.
_SMALL_INT = 10


@dataclass
class AgentRun:
    run_id: str
    question: str
    model: str
    answer: str | None = None
    stop_reason: str = ""
    error: str | None = None
    steps_used: int = 0
    total_latency_ms: int = 0
    unsupported_numbers: list[str] = field(default_factory=list)
    guard_triggers: list[dict[str, Any]] = field(default_factory=list)
    records: list[dict[str, Any]] = field(default_factory=list)
    trace_path: Path | None = None


def _ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


def _call_key(name: str, arguments: Any) -> str:
    """Identifies a call: the tool and its arguments, key order ignored."""
    if isinstance(arguments, str):
        with contextlib.suppress(ValueError):
            arguments = json.loads(arguments)
    return json.dumps([name, arguments], sort_keys=True, default=str)


def _source_numbers(texts: Iterable[str]) -> tuple[set[str], list[float]]:
    tokens: set[str] = set()
    values: list[float] = []
    for text in texts:
        for match in _JSON_NUMBER.findall(text):
            value = abs(float(match))
            tokens.add(match.lstrip("-"))
            values.append(value)
    return tokens, values


def unsupported_numbers(answer: str, sources: Iterable[str]) -> list[str]:
    """
    Numbers in `answer` not found in `sources`. A number counts as found if
    it appears verbatim, or if some source number rounds to it at the
    answer's precision, directly or as a percentage (0.1234 -> 12.3%).
    Dates must appear verbatim. Sign is ignored ("-0.20" vs "a 0.20 drawdown").
    """
    sources = list(sources)
    tokens, values = _source_numbers(sources)
    joined = "\n".join(sources)
    missing = [date for date in _DATE.findall(answer) if date not in joined]
    for match in _NUMBER.findall(_DATE.sub(" ", answer)):
        token = match.rstrip("%").replace(",", "").lstrip("-")
        value = float(token)
        decimals = len(token.split(".")[1]) if "." in token else 0
        if token in tokens or (decimals == 0 and value <= _SMALL_INT):
            continue
        if any(round(v, decimals) == value or round(v * 100, decimals) == value
               for v in values):
            continue
        missing.append(match)
    return missing


def _variant(result: dict[str, Any]) -> str:
    return json.dumps([result.get("strategy"), result.get("params")], sort_keys=True)


def rank_backtests(latest: dict[str, Any],
                   backtests: list[dict[str, Any]]) -> dict[str, Any] | None:
    """
    The run's succeeded backtests on `latest`'s ticker, window and cost,
    ranked by sharpe_out_of_sample (highest first), or None when fewer than
    two strategies (or parameter sets) share them. Ties share a rank.
    The same strategy run twice with the same parameters counts once.
    """
    window = ("ticker", "start", "end_exclusive", "cost_bps")
    same = {}
    for result in backtests:
        if all(result.get(k) == latest.get(k) for k in window):
            same[_variant(result)] = result
    if len(same) < 2:
        return None
    ranked = sorted((r for r in same.values() if r.get(RANKED_BY) is not None),
                    key=lambda r: (-r[RANKED_BY], r["strategy"]))
    names = [r["strategy"] for r in same.values()]
    entries, rank = [], 0
    for position, result in enumerate(ranked):
        if position == 0 or result[RANKED_BY] != ranked[position - 1][RANKED_BY]:
            rank = position + 1
        entry = {"rank": rank, "strategy": result["strategy"], RANKED_BY: result[RANKED_BY],
                 "out_of_sample_from": result.get("out_of_sample_from")}
        if names.count(result["strategy"]) > 1:
            entry["params"] = result.get("params")
        entries.append(entry)
    ranking: dict[str, Any] = {f"ranking_by_{RANKED_BY}": entries}
    if entries:
        top = [e["strategy"] for e in entries if e["rank"] == 1]
        ranking[f"highest_{RANKED_BY}"] = top[0] if len(top) == 1 else top
    unranked = [r["strategy"] for r in same.values() if r.get(RANKED_BY) is None]
    if unranked:
        ranking["not_ranked"] = {"strategies": unranked,
                                 "reason": f"{RANKED_BY} is null (no out-of-sample days)"}
    return ranking


class Agent:
    def __init__(self, llm: OllamaClient, tools: Toolbox, *, trace_dir: str | Path,
                 max_steps: int = MAX_STEPS, api_url: str = "") -> None:
        if not 1 <= max_steps <= MAX_STEPS:
            raise ValueError(f"max_steps must be 1 to {MAX_STEPS}, got {max_steps}")
        self.llm = llm
        self.tools = tools
        self.trace_dir = Path(trace_dir)
        self.max_steps = max_steps
        self.api_url = api_url

    def ask(self, question: str) -> AgentRun:
        started = time.perf_counter()
        now = datetime.now(UTC)
        run = AgentRun(run_id=uuid.uuid4().hex[:12], question=question, model=self.llm.model)
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        run.trace_path = self.trace_dir / f"{now:%Y%m%dT%H%M%SZ}-{run.run_id}.jsonl"
        with run.trace_path.open("a", encoding="utf-8") as trace:
            def record(entry: dict[str, Any]) -> None:
                run.records.append(entry)
                trace.write(json.dumps(entry, default=str) + "\n")
                trace.flush()

            record({"type": "start", "run_id": run.run_id, "started_at": now.isoformat(),
                    "question": question, "model": run.model, "api_url": self.api_url,
                    "max_steps": self.max_steps})
            self._loop(run, record)
            run.total_latency_ms = _ms(started)
            record({"type": "end", "answer": run.answer, "stop_reason": run.stop_reason,
                    "error": run.error, "steps_used": run.steps_used,
                    "total_latency_ms": run.total_latency_ms,
                    "unsupported_numbers": run.unsupported_numbers,
                    "guard_triggers": run.guard_triggers})
        return run

    def _loop(self, run: AgentRun, record: Any) -> None:
        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT},
                                          {"role": "user", "content": run.question}]
        sources = [run.question]
        schemas = self.tools.schemas()
        previous: str | None = None
        room = self.llm.num_ctx - int(OPTIONS["num_predict"])
        used: int | None = None          # the previous call's prompt + reply tokens
        new_chars = 0                    # tool results added since that call
        backtests: list[dict[str, Any]] = []   # succeeded backtest results, for ranking
        guarded = False                  # the grounding guard has had its one retry

        for step in range(1, self.max_steps + 1):
            if used is not None and used + new_chars // CHARS_PER_TOKEN > room:
                estimate = used + new_chars // CHARS_PER_TOKEN
                run.stop_reason = "context_full"
                run.error = (f"the next prompt (about {estimate} tokens) would leave less than "
                             f"num_predict={OPTIONS['num_predict']} tokens of the "
                             f"num_ctx={self.llm.num_ctx} context for the reply")
                return
            run.steps_used = step
            started = time.perf_counter()
            try:
                reply = self.llm.chat(messages, schemas)
            except OllamaError as exc:
                record({"type": "model", "step": step, "latency_ms": _ms(started),
                        "tool_calls": [], "content": None, "error": str(exc)})
                run.stop_reason, run.error = "model_error", str(exc)
                return
            message = reply.message
            calls = message.get("tool_calls") or []
            content = _THINK.sub("", message.get("content") or "").strip()
            record({"type": "model", "step": step, "latency_ms": _ms(started),
                    "tool_calls": [c.get("function", {}).get("name") for c in calls],
                    "done_reason": reply.done_reason, **reply.usage(),
                    "content": content[:500] or None})

            if reply.prompt_eval_count is not None:
                used, new_chars = reply.prompt_eval_count + (reply.eval_count or 0), 0

            if not calls and reply.done_reason == "length":
                # Cut off at num_predict: a fragment, often of reasoning
                # (a thinking model writes it into content), not an answer.
                run.stop_reason = "truncated"
                run.error = ("the model's reply hit the num_predict limit before it called "
                             "a tool or finished an answer")
                return
            if not calls:
                if not content:
                    run.stop_reason = "empty_answer"
                    run.error = "the model replied with neither a tool call nor an answer"
                    return
                text_call = _TEXT_CALL.search(content) is not None
                numbers = [] if text_call else unsupported_numbers(content, sources)
                if (text_call or numbers) and not guarded and step < self.max_steps:
                    guarded = True
                    reason = "tool_call_as_text" if text_call else "unsupported_numbers"
                    trigger = {"step": step, "reason": reason, "numbers": numbers}
                    run.guard_triggers.append(trigger)
                    record({"type": "guard"} | trigger)
                    corrective = (GUARD_TEXT_CALL if text_call
                                  else GUARD_NUMBERS.format(numbers=", ".join(numbers)))
                    messages.append({"role": "assistant", "content": content})
                    messages.append({"role": "user", "content": corrective})
                    continue
                if text_call:
                    run.stop_reason = "tool_call_as_text"
                    run.error = ("the model wrote a tool call as text instead of making it, "
                                 "after being told to make a real call" if guarded else
                                 "the model wrote a tool call as text instead of making it")
                    return
                run.answer, run.stop_reason = content, "answered"
                run.unsupported_numbers = numbers
                return

            messages.append({"role": "assistant", "content": message.get("content") or "",
                             "tool_calls": calls})
            for call in calls:
                function = call.get("function", {})
                name, arguments = function.get("name", ""), function.get("arguments")
                key = _call_key(name, arguments)
                if key == previous:
                    error = (f"repeated call: {name} with the same arguments as the call "
                             f"before it; stopping")
                    record({"type": "tool", "step": step, "tool": name, "args": arguments,
                            "result_summary": None, "latency_ms": 0, "error": error})
                    run.stop_reason, run.error = "repeated_call", error
                    return
                previous = key
                started = time.perf_counter()
                outcome = self.tools.call(name, arguments)
                result = outcome.result
                ranking = None
                if name in ("run_backtest", "get_backtest") and result.get("status") == \
                        "succeeded":
                    backtests.append(result)
                    ranking = rank_backtests(result, backtests)
                    if ranking is not None:
                        result = result | ranking
                record({"type": "tool", "step": step, "tool": name, "args": arguments,
                        "result_summary": outcome.summary, "latency_ms": _ms(started),
                        "error": outcome.error,
                        "ranking": None if ranking is None else
                        ranking.get(f"highest_{RANKED_BY}")})
                content_json = json.dumps(result, default=str)
                new_chars += len(content_json)
                sources.append(content_json)
                messages.append({"role": "tool", "tool_name": name, "content": content_json})

        run.stop_reason = "max_steps"
        run.error = f"no answer after {self.max_steps} model calls"
