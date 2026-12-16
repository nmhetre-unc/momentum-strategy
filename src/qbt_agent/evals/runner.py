"""
Runs eval cases through the real agent loop and grades them.

For each case: make its reference calls (and its expect_error calls)
directly through the Toolbox, without the model; ask the agent the
question; grade the run against the references. The agent, its prompt
and its tools are exactly what `python -m qbt_agent ask` uses; the
runner only records each tool call's full result, which the trace
summarizes.

One throwaway model call before the first case loads the model and
caches the system prompt and tool schemas, so the first case's latency
is not a cold load (see results/agent/latency.json).
"""

import hashlib
import json
import os
import re
import subprocess
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx2

from qbt_agent.agent import SYSTEM_PROMPT, Agent, AgentRun
from qbt_agent.api_client import ApiClient
from qbt_agent.evals.cases import Case
from qbt_agent.evals.graders import RunRecord, ToolCall, grade
from qbt_agent.evals.report import markdown, summarize
from qbt_agent.ollama import OllamaClient
from qbt_agent.settings import AgentSettings
from qbt_agent.tools import Toolbox, ToolOutcome


class RecordingToolbox(Toolbox):
    """The agent's Toolbox, keeping every call's full result for grading."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.calls: list[ToolCall] = []

    def call(self, name: str, arguments: Any) -> ToolOutcome:
        outcome = super().call(name, arguments)
        self.calls.append(ToolCall(name=name, args=arguments, result=outcome.result,
                                   error=outcome.error))
        return outcome


def safe_name(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model)


def _key(tool: str, args: dict[str, Any]) -> str:
    return json.dumps([tool, args], sort_keys=True)


class References:
    """Reference calls, made once each across all cases."""

    def __init__(self, toolbox: Toolbox) -> None:
        self.toolbox = toolbox
        self.cache: dict[str, ToolOutcome] = {}

    def call(self, tool: str, args: dict[str, Any]) -> ToolOutcome:
        key = _key(tool, args)
        if key not in self.cache:
            self.cache[key] = self.toolbox.call(tool, dict(args))
        return self.cache[key]

    def for_case(self, case: Case) -> tuple[dict[str, dict[str, Any]], str | None]:
        """The case's reference results, or why the case can't be graded."""
        results: dict[str, dict[str, Any]] = {}
        for label, ref in case.reference.items():
            outcome = self.call(ref.tool, ref.args)
            if outcome.error:
                return results, f"reference {label} failed: {outcome.error}"
            results[label] = outcome.result
        for ref in case.expect_error:
            outcome = self.call(ref.tool, ref.args)
            if not outcome.error:
                return results, (f"{ref.tool}({json.dumps(ref.args)}) was expected to fail but "
                                 f"returned {outcome.summary}")
        return results, None


def record_of(run: AgentRun, calls: list[ToolCall]) -> RunRecord:
    return RunRecord(
        question=run.question, answer=run.answer, stop_reason=run.stop_reason,
        steps=run.steps_used, latency_ms=run.total_latency_ms, tool_calls=list(calls),
        model_calls=[r for r in run.records if r["type"] == "model"])


def _run_dict(record: RunRecord, run: AgentRun) -> dict[str, Any]:
    return {
        "answer": record.answer,
        "stop_reason": record.stop_reason,
        "error": run.error,
        "steps": record.steps,
        "latency_ms": record.latency_ms,
        "prompt_tokens": sum(m.get("prompt_eval_count") or 0 for m in record.model_calls),
        "eval_tokens": sum(m.get("eval_count") or 0 for m in record.model_calls),
        "tool_calls": [asdict(c) for c in record.tool_calls],
        "guard_triggers": run.guard_triggers,
        "trace_path": str(run.trace_path),
    }


def _git_commit() -> str | None:
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "src/qbt_agent"],
                               capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return head + (" + uncommitted src/qbt_agent changes" if dirty else "")


def _ollama_info(http: httpx2.Client, model: str) -> dict[str, Any]:
    """Ollama's version and the model's digest and details; None where unavailable."""
    info: dict[str, Any] = {"ollama_version": None, "model_digest": None, "model_details": None}
    try:
        info["ollama_version"] = http.get("/api/version").json().get("version")
        tags = http.get("/api/tags").json().get("models", [])
        for tag in tags:
            if model in (tag.get("name"), tag.get("model")):
                info["model_digest"] = tag.get("digest")
                info["model_details"] = tag.get("details")
    except (httpx2.HTTPError, ValueError, AttributeError):
        pass
    return info


PARTIAL_SUFFIX = ".partial.jsonl"


class ResumeError(Exception):
    """A partial run is in the way, missing, or does not match this run."""


def partial_path(out_dir: Path, stem: str) -> Path:
    return out_dir / f"{stem}{PARTIAL_SUFFIX}"


def load_partial(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], int]:
    """
    The partial file's header, its finished case rows, and how many
    sessions wrote it. A last line cut off mid-write (a crash) is ignored,
    so that case runs again; damage anywhere else is an error.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    entries = []
    for number, line in enumerate(lines, start=1):
        try:
            entries.append(json.loads(line))
        except ValueError:
            if number == len(lines):
                break
            raise ResumeError(f"{path}:{number} is not valid JSON") from None
    if not entries or entries[0].get("type") != "header":
        raise ResumeError(f"{path} has no header line")
    rows = [e["row"] for e in entries if e.get("type") == "case"]
    sessions = 1 + sum(1 for e in entries if e.get("type") == "resume")
    return entries[0], rows, sessions


def _trim_cut_line(path: Path) -> None:
    """Drops a last line cut off mid-write, so new lines start on a line of their own."""
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        path.write_bytes(data[:data.rfind(b"\n") + 1])


def _append(handle: Any, entry: dict[str, Any]) -> None:
    """One line, on disk before the next case starts."""
    handle.write(json.dumps(entry, default=str) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def run_evals(cases: list[Case], *, model: str, settings: AgentSettings, cases_file: Path,
              out_dir: Path, stem: str, resume: bool = False,
              ollama_transport: httpx2.BaseTransport | None = None,
              api_transport: httpx2.BaseTransport | None = None,
              progress: bool = True) -> tuple[dict[str, Any], Path, Path]:
    """
    Runs and grades `cases`; writes <stem>.json and <stem>.md under out_dir.

    Each finished case is appended to <stem>.partial.jsonl at once, so a
    crash loses at most the case in progress. With `resume`, the cases
    already in that file are kept and skipped; it must have been written
    for the same model, cases file, num_ctx and commit. The partial file
    is removed once the full report is written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    partial = partial_path(out_dir, stem)
    cases_sha256 = hashlib.sha256(cases_file.read_bytes()).hexdigest()
    expected = {"model": model, "cases_sha256": cases_sha256, "num_ctx": settings.num_ctx,
                "git_commit": _git_commit()}
    done: list[dict[str, Any]] = []
    sessions = 1
    if partial.exists():
        if not resume:
            raise ResumeError(f"{partial} exists from an unfinished run: pass --resume to "
                              f"continue it, or delete it to start over")
        header, done, sessions = load_partial(partial)
        _trim_cut_line(partial)
        mismatched = {k: (header.get(k), v) for k, v in expected.items() if header.get(k) != v}
        if mismatched:
            details = "; ".join(f"{k}: was {a!r}, now {b!r}" for k, (a, b) in mismatched.items())
            raise ResumeError(f"cannot resume {partial}: {details}")
        sessions += 1
    elif resume:
        raise ResumeError(f"nothing to resume: {partial} does not exist")
    else:
        header = {"type": "header", **expected,
                  "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
                  "cases_file": str(cases_file), "keep_alive": settings.keep_alive}
        with partial.open("a", encoding="utf-8") as handle:
            _append(handle, header)

    done_ids = {row["id"] for row in done}
    remaining = [case for case in cases if case.id not in done_ids]
    rows: dict[str, dict[str, Any]] = {row["id"]: row for row in done}
    if progress and done:
        print(f"resuming {partial.name}: {len(done)} cases done, {len(remaining)} to run",
              flush=True)

    llm = OllamaClient(settings.ollama_url, model, timeout=settings.ollama_timeout_seconds,
                       num_ctx=settings.num_ctx, keep_alive=settings.keep_alive,
                       transport=ollama_transport)
    meta = httpx2.Client(base_url=settings.ollama_url, transport=ollama_transport, timeout=30)
    api = ApiClient(settings.api_url, transport=api_transport)
    warmup_ms = None
    try:
        tools = RecordingToolbox(api, backtest_timeout_seconds=settings.backtest_timeout_seconds,
                                 poll_seconds=settings.poll_seconds)
        references = References(Toolbox(api,
                                         backtest_timeout_seconds=settings.backtest_timeout_seconds,
                                         poll_seconds=settings.poll_seconds))
        agent = Agent(llm, tools, trace_dir=Path(settings.trace_dir) / "evals" / stem,
                      api_url=settings.api_url)
        info = _ollama_info(meta, model)

        with partial.open("a", encoding="utf-8") as handle:
            if sessions > 1:
                _append(handle, {"type": "resume",
                                 "at": datetime.now(UTC).isoformat(timespec="seconds")})
            if remaining:
                warm = time.perf_counter()
                llm.chat([{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": "Reply with the word ready."}],
                         Toolbox.schemas())
                warmup_ms = round((time.perf_counter() - warm) * 1000)

            for case in remaining:
                number = cases.index(case) + 1
                row: dict[str, Any] = {"id": case.id, "category": case.category,
                                       "question": case.question}
                refs, invalid = references.for_case(case)
                row["references"] = refs
                if invalid:
                    row["invalid"] = invalid
                    if progress:
                        print(f"[{number}/{len(cases)}] {case.id}: INVALID ({invalid})",
                              flush=True)
                else:
                    tools.calls.clear()
                    run = agent.ask(case.question)
                    record = record_of(run, tools.calls)
                    graded = grade(case, refs, record)
                    row["run"] = _run_dict(record, run)
                    row["grade"] = graded.as_dict()
                    if progress:
                        verdict = ("pass" if graded.success
                                   else "FAIL: " + "; ".join(graded.failures))
                        print(f"[{number}/{len(cases)}] {case.id}: "
                              f"{record.latency_ms / 1000:.1f} s, {record.stop_reason}, tools "
                              f"{[c.name for c in record.tool_calls]} -> {verdict}", flush=True)
                rows[case.id] = row
                _append(handle, {"type": "case", "row": row})
    finally:
        llm.close()
        meta.close()
        api.close()

    results = [rows[case.id] for case in cases if case.id in rows]
    report: dict[str, Any] = {
        "date": header["started_at"][:10],
        "started_at": header["started_at"],
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sessions": sessions,
        "environment": {
            "model": model, **info,
            "num_ctx": settings.num_ctx, "keep_alive": settings.keep_alive,
            "api_url": settings.api_url, "git_commit": expected["git_commit"],
            "cases_file": str(cases_file), "cases_sha256": cases_sha256,
            # The last session's warm-up call (None if it had nothing left to run).
            "warmup_ms": warmup_ms,
        },
        "summary": summarize(results),
        "cases": results,
    }
    json_path, md_path = out_dir / f"{stem}.json", out_dir / f"{stem}.md"
    json_path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    md_path.write_text(markdown(report), encoding="utf-8")
    partial.unlink()
    return report, json_path, md_path
