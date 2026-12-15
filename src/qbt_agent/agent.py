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

Ollama does not fail when a prompt outgrows num_ctx: it silently drops
the oldest messages, so the model would answer without some of its tool
results. The loop stops first: before a call, when the previous prompt
plus its reply plus the new tool results (at a conservative
CHARS_PER_TOKEN) would leave less than num_predict tokens of room; and
after one, when Ollama reports a shorter prompt than the call before it
(the conversation only grows, so a shorter prompt means it dropped some).

Every run is traced to its own JSONL file, written as it goes so a run
that dies part way still leaves its steps:

    {"type": "start", run_id, started_at, question, model, api_url, max_steps}
    {"type": "model", step, latency_ms, tool_calls, done_reason, prompt_eval_count,
                      eval_count, eval_duration, prompt_eval_duration, load_duration,
                      total_duration (durations in ns), content}       per model call
    {"type": "tool",  step, tool, args, result_summary, latency_ms, error}
    {"type": "end",   answer, stop_reason, error, steps_used, total_latency_ms,
                      unsupported_numbers}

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
from qbt_agent.tools import Toolbox

MAX_STEPS = 8

SYSTEM_PROMPT = """\
You answer questions about trading-strategy backtests and monthly prediction models \
by calling tools on a backtest service.

Rules:
- Every number in your answer must be copied from a tool result in this conversation. \
Never estimate, recall or calculate a number yourself. If the tools can't give it, say so.
- Call list_strategies when you need strategy names or parameters.
- run_backtest dates are YYYY-MM-DD; start is inclusive, end is exclusive. If the question \
gives no ticker, use SPY. If it gives no end date, use 2025-01-01. "Since 2015" means \
start 2015-01-01.
- To compare strategies, run each with the same ticker, dates and cost_bps.
- Out-of-sample Sharpe means the sharpe_out_of_sample field, never sharpe_full_window. \
For a strategy that learns from history it covers only the days after its training \
period, so read sharpe_out_of_sample_basis and say which window each number covers.
- If a tool returns an error, fix the arguments and call it again, or explain the error.
- Never call the same tool with the same arguments twice.
- Answer in a few sentences: the conclusion, the numbers, the ticker and the windows."""

STOP_REASONS = ("answered", "max_steps", "repeated_call", "model_error", "empty_answer",
                "truncated", "context_full")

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
                    "unsupported_numbers": run.unsupported_numbers})
        return run

    def _loop(self, run: AgentRun, record: Any) -> None:
        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT},
                                          {"role": "user", "content": run.question}]
        sources = [run.question]
        schemas = self.tools.schemas()
        previous: str | None = None
        room = self.llm.num_ctx - int(OPTIONS["num_predict"])
        last_prompt: int | None = None   # the previous call's prompt tokens
        used: int | None = None          # ... plus its reply's tokens
        new_chars = 0                    # tool results added since that call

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

            prompt = reply.prompt_eval_count
            if prompt is not None and last_prompt is not None and prompt < last_prompt:
                run.stop_reason = "context_full"
                run.error = (f"Ollama read a {prompt}-token prompt after a {last_prompt}-token "
                             f"one: it dropped messages to fit num_ctx={self.llm.num_ctx}")
                return
            if prompt is not None:
                last_prompt = prompt
                used, new_chars = prompt + (reply.eval_count or 0), 0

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
                run.answer, run.stop_reason = content, "answered"
                run.unsupported_numbers = unsupported_numbers(content, sources)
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
                record({"type": "tool", "step": step, "tool": name, "args": arguments,
                        "result_summary": outcome.summary, "latency_ms": _ms(started),
                        "error": outcome.error})
                content_json = json.dumps(outcome.result, default=str)
                new_chars += len(content_json)
                sources.append(content_json)
                messages.append({"role": "tool", "tool_name": name, "content": content_json})

        run.stop_reason = "max_steps"
        run.error = f"no answer after {self.max_steps} model calls"
