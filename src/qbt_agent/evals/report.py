"""
Metrics over graded cases, and the markdown summary.

  task_success_rate        passed cases / graded cases
  tool_precision           distinct tools called that the case allows / distinct tools called
  tool_recall              required tools called / required tools (micro, over all cases)
  tool_order_accuracy      cases whose required tools came in the set order / cases with one
  argument_accuracy        argument constraints met / argument constraints
  hallucinated_answer_rate answers quoting a number found in no tool result / answers
  hallucinated_numbers     how many such numbers, in all
  steps, latency_ms        p50 and p95 (and mean steps)
  guard_triggers           runs where the agent's grounding guard sent a corrective
                           message, and its triggers by reason
  tokens                   per case: prompt tokens summed over its model calls (Ollama counts
                           the cached prefix too) and generated tokens

Cases whose reference calls failed are invalid: listed, not graded.
"""

import statistics
from collections import Counter
from typing import Any

from qbt_agent.evals.cases import CATEGORIES


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile (q in 0-100); None for no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, -(-len(ordered) * q // 100))  # ceil(n * q / 100), at least 1
    return ordered[int(rank) - 1]


def _rate(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else round(numerator / denominator, 4)


def _guard_counts(graded: list[dict[str, Any]]) -> dict[str, int]:
    """Runs where the grounding guard fired, and its triggers by reason."""
    triggers = [t for r in graded for t in r["run"].get("guard_triggers") or []]
    reasons = Counter(t["reason"] for t in triggers)
    return {"runs": sum(1 for r in graded if r["run"].get("guard_triggers")),
            "unsupported_numbers": reasons["unsupported_numbers"],
            "tool_call_as_text": reasons["tool_call_as_text"]}


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    graded = [r for r in results if r.get("grade")]
    grades = [r["grade"] for r in graded]
    answered = [g for g in grades if g["answered"]]
    ordered = [g for g in grades if g["order_ok"] is not None]
    tp = sum(g["tool_true_positive"] for g in grades)
    fp = sum(g["tool_false_positive"] for g in grades)
    steps = [r["run"]["steps"] for r in graded]
    latency = [r["run"]["latency_ms"] for r in graded]
    prompt_tokens = [r["run"]["prompt_tokens"] for r in graded]
    eval_tokens = [r["run"]["eval_tokens"] for r in graded]
    by_category = {}
    for category in CATEGORIES:
        rows = [r for r in graded if r["category"] == category]
        if rows:
            passed = sum(1 for r in rows if r["grade"]["success"])
            by_category[category] = {"cases": len(rows), "passed": passed,
                                     "success_rate": _rate(passed, len(rows))}
    return {
        "cases": len(results),
        "graded": len(graded),
        "invalid": [r["id"] for r in results if not r.get("grade")],
        "passed": sum(1 for g in grades if g["success"]),
        "task_success_rate": _rate(sum(1 for g in grades if g["success"]), len(grades)),
        "tool_precision": _rate(tp, tp + fp),
        "tool_recall": _rate(sum(g["tool_required_hit"] for g in grades),
                             sum(g["tool_required"] for g in grades)),
        "tool_order_accuracy": _rate(sum(1 for g in ordered if g["order_ok"]), len(ordered)),
        "argument_accuracy": _rate(sum(g["args_satisfied"] for g in grades),
                                   sum(g["args_total"] for g in grades)),
        "answered": len(answered),
        "hallucinated_answer_rate": _rate(sum(1 for g in answered if g["hallucinated"]),
                                          len(answered)),
        "hallucinated_numbers": sum(len(g["hallucinated"]) for g in answered),
        "steps": {"p50": percentile(steps, 50), "p95": percentile(steps, 95),
                  "mean": round(statistics.fmean(steps), 2) if steps else None},
        "latency_ms": {"p50": percentile(latency, 50), "p95": percentile(latency, 95)},
        "tokens_per_case": {
            "prompt_p50": percentile(prompt_tokens, 50),
            "prompt_mean": round(statistics.fmean(prompt_tokens)) if prompt_tokens else None,
            "generated_p50": percentile(eval_tokens, 50),
            "generated_mean": round(statistics.fmean(eval_tokens)) if eval_tokens else None,
        },
        "stop_reasons": dict(Counter(r["run"]["stop_reason"] for r in graded)),
        "guard_triggers": _guard_counts(graded),
        "by_category": by_category,
    }


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.0f}%"


def _seconds(ms: float | None) -> str:
    return "n/a" if ms is None else f"{ms / 1000:.1f} s"


def markdown(report: dict[str, Any]) -> str:
    s = report["summary"]
    env = report["environment"]
    lines = [
        f"# Agent eval: {env['model']} ({report['date']})",
        "",
        f"{s['graded']} cases graded from `{env['cases_file']}`"
        + (f"; invalid (reference failed): {', '.join(s['invalid'])}" if s["invalid"] else "")
        + f". Ollama {env.get('ollama_version') or '?'}, num_ctx {env['num_ctx']}, "
          f"commit {env['git_commit']}.",
        "",
        *([f"Run in {report['sessions']} sessions (resumed after an interruption); each "
           f"session began with a warm-up call.\n"] if report.get("sessions", 1) > 1 else []),
        *[f"Regraded {r['at'][:10]} without a rerun: {r['reason']}. Changed: "
          f"{', '.join(r['changed']) or 'none'}.\n" for r in report.get("regraded", [])],
        "| metric | value |",
        "|---|---|",
        f"| task success | {_pct(s['task_success_rate'])} ({s['passed']}/{s['graded']}) |",
        f"| tool precision / recall | {_pct(s['tool_precision'])} / {_pct(s['tool_recall'])} |",
        f"| tool order | {_pct(s['tool_order_accuracy'])} |",
        f"| argument accuracy | {_pct(s['argument_accuracy'])} |",
        f"| answers with a hallucinated number | {_pct(s['hallucinated_answer_rate'])} "
        f"({s['hallucinated_numbers']} numbers) |",
        f"| steps p50 / p95 (mean) | {s['steps']['p50']} / {s['steps']['p95']} "
        f"({s['steps']['mean']}) |",
        f"| latency p50 / p95 | {_seconds(s['latency_ms']['p50'])} / "
        f"{_seconds(s['latency_ms']['p95'])} |",
        f"| tokens per case, prompt / generated (mean) | "
        f"{s['tokens_per_case']['prompt_mean']} / {s['tokens_per_case']['generated_mean']} |",
        f"| grounding guard triggered | {s['guard_triggers']['runs']} runs (unsupported "
        f"numbers {s['guard_triggers']['unsupported_numbers']}, tool call as text "
        f"{s['guard_triggers']['tool_call_as_text']}) |",
        f"| stop reasons | {', '.join(f'{k} {v}' for k, v in sorted(s['stop_reasons'].items()))} |",
        "",
        "| category | passed |",
        "|---|---|",
    ]
    for category, row in s["by_category"].items():
        lines.append(f"| {category} | {row['passed']}/{row['cases']} |")
    failing = [r for r in report["cases"] if r.get("grade") and not r["grade"]["success"]]
    lines += ["", f"## Failing cases ({len(failing)})", ""]
    for r in failing:
        why = "; ".join(r["grade"]["failures"]) or "?"
        extra = (f" Arguments: {'; '.join(r['grade']['arg_failures'])}."
                 if r["grade"]["arg_failures"] else "")
        tools = ", ".join(t["name"] for t in r["run"]["tool_calls"]) or "none"
        lines.append(f"- `{r['id']}` ({r['category']}): {why}. Tools: {tools}.{extra}")
    for r in report["cases"]:
        if not r.get("grade"):
            lines.append(f"- `{r['id']}` invalid: {r.get('invalid')}")
    return "\n".join(lines) + "\n"
