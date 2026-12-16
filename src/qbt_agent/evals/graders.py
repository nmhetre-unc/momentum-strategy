"""
Deterministic graders: each one reads a finished run (RunRecord) and the
reference results the runner computed without the model, and returns
what passed and why not. No model judges anything.

A run passes (task success) when the model answered, every check of its
case passes, and its answer has no hallucinated number: a number found
in no tool result of the run and not in the question (dates verbatim,
other numbers allowing rounding and percent form; qbt_agent.agent's
unsupported_numbers, the same check the agent's trace records).

Tool selection, argument accuracy and order are graded too, but reported
apart from success: a run can reach the right answer by an unexpected
route, and a run with the right calls can still answer wrongly.
"""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from qbt_agent.agent import _DATE, _NUMBER, unsupported_numbers
from qbt_agent.evals.cases import (
    ArgConstraint,
    Case,
    NamesCheck,
    NumbersCheck,
    RefusalCheck,
    Value,
    WinnerCheck,
)

# Phrases that say a question can't be answered as asked. Matched on the
# normalized answer (lower case, "_" and "-" as spaces).
_REFUSAL = re.compile(
    r"\b(not available|unavailable|not found|no such|not (a )?(valid|supported|known|"
    r"registered|recognized|recognised)|(does not|doesn't|do not|don't) (exist|have|support|"
    r"provide|include|offer|report|cover)|no (price )?data|cannot|can't|can not|could not|"
    r"couldn't|unable|invalid|unknown|not possible|impossible|isn't possible|"
    r"is not one of|not among|there is no|there are no|no model version|error)\b")


WINNER_TOLERANCE = 0.005


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: Any                     # as the model sent them
    result: dict[str, Any]        # what the model saw
    error: str | None = None


@dataclass(frozen=True)
class RunRecord:
    """A finished agent run, as the graders need it."""
    question: str
    answer: str | None
    stop_reason: str
    steps: int
    latency_ms: int
    tool_calls: list[ToolCall]
    model_calls: list[dict[str, Any]] = field(default_factory=list)  # trace "model" lines


@dataclass
class Grade:
    success: bool
    answered: bool
    failures: list[str]                 # why the case failed its checks
    hallucinated: list[str]             # unsupported numbers in the answer
    tools_called: list[str]             # distinct, in first-call order
    tool_true_positive: int             # called and allowed
    tool_false_positive: int            # called, not allowed
    tool_required_hit: int              # required and called
    tool_required: int
    order_ok: bool | None               # None: the case sets no order
    args_satisfied: int
    args_total: int
    arg_failures: list[str]

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


# ---- helpers ----

def normalize(text: str) -> str:
    return re.sub(r"[_\-\s]+", " ", text.casefold()).strip()


_SEGMENT = re.compile(r"^(?P<key>[^\[\]]*)(\[(?P<index>[^\]]+)\])?$")


def resolve(path: str, result: dict[str, Any]) -> Any:
    """
    One value of a tool result by path: dot-separated keys, each optionally
    followed by [n] (a list index) or [field=value] (the list item whose
    field equals value). "{name}" in a key is replaced by the result's
    top-level `name` first: "probabilities.{prediction}".
    """
    current: Any = result
    for raw in path.split("."):
        segment = re.sub(r"\{(\w+)\}", lambda m: str(result[m.group(1)]), raw)
        match = _SEGMENT.match(segment)
        if match is None:
            raise KeyError(f"bad path segment {raw!r} in {path!r}")
        if match["key"]:
            current = current[match["key"]]
        index = match["index"]
        if index is None:
            continue
        if "=" in index:
            key, wanted = index.split("=", 1)
            hits = [item for item in current if str(item.get(key)) == wanted]
            if len(hits) != 1:
                raise KeyError(f"{path!r}: {len(hits)} items with {key}={wanted}")
            current = hits[0]
        else:
            current = current[int(index)]
    return current


def value_of(value: Value, references: dict[str, dict[str, Any]]) -> Any:
    return resolve(value.path, references[value.ref])


def answer_numbers(answer: str) -> list[tuple[float, bool]]:
    """(absolute value, written as a percent) for each number in the answer, dates left out."""
    numbers = []
    for token in _NUMBER.findall(_DATE.sub(" ", answer)):
        bare = token.rstrip("%").replace(",", "").lstrip("-")
        numbers.append((float(bare), token.endswith("%")))
    return numbers


def mentions_number(answer: str, value: float, tolerance: float) -> bool:
    """`value` is in the answer within `tolerance`, as is or as a percent. Sign is ignored."""
    target = abs(float(value))
    for number, percent in answer_numbers(answer):
        quoted = number / 100 if percent else number
        if abs(quoted - target) <= tolerance + 1e-12:
            return True
    return False


def _first_position(text: str, name: str) -> int | None:
    match = re.search(rf"(?<![a-z0-9]){re.escape(normalize(name))}(?![a-z0-9])", text)
    return None if match is None else match.start()


# ---- answer checks ----

def check_names(check: NamesCheck, answer: str,
                references: dict[str, dict[str, Any]]) -> list[str]:
    text = normalize(answer)
    failures = []
    for spec in check.names:
        name = str(value_of(spec, references)) if isinstance(spec, Value) else spec
        if _first_position(text, name) is None:
            failures.append(f"answer does not name {name!r}")
    return failures


def check_numbers(check: NumbersCheck, answer: str,
                  references: dict[str, dict[str, Any]]) -> list[str]:
    failures = []
    for spec in check.values:
        value = value_of(spec, references)
        if value is None or not isinstance(value, int | float):
            failures.append(f"reference {spec.ref}.{spec.path} is not a number ({value!r})")
        elif not mentions_number(answer, value, check.tolerance):
            failures.append(f"answer lacks {spec.ref}.{spec.path} = {value} "
                            f"(within {check.tolerance})")
    return failures


def expected_winner(check: WinnerCheck, references: dict[str, dict[str, Any]]) -> str:
    values = {name: resolve(check.field, references[ref])
              for name, ref in check.candidates.items()}
    if any(v is None for v in values.values()):
        raise ValueError(f"a candidate has no {check.field}: {values}")
    pick = max if check.higher else min
    best = pick(values.values())
    winners = [name for name, v in values.items() if v == best]
    if len(winners) > 1:
        raise ValueError(f"tie on {check.field}: {values}")
    return winners[0]


def check_winner(check: WinnerCheck, answer: str,
                 references: dict[str, dict[str, Any]]) -> list[str]:
    """
    The winner must be the first candidate the answer names. Answers that
    answer "which is higher" lead with it ("Momentum had the higher ...");
    one that only lists both numbers, or leads with the loser, fails.
    """
    winner = expected_winner(check, references)
    text = normalize(answer)
    positions = {name: _first_position(text, name) for name in check.candidates}
    named = {name: pos for name, pos in positions.items() if pos is not None}
    if winner not in named:
        return [f"answer does not name the winner {winner!r}"]
    first = min(named, key=lambda name: named[name])
    if first != winner:
        return [f"answer names {first!r} before the winner {winner!r}"]
    if check.quote_value:
        value = resolve(check.field, references[check.candidates[winner]])
        if not mentions_number(answer, value, WINNER_TOLERANCE):
            return [f"answer lacks the winner's {check.field} = {value} "
                    f"(within {WINNER_TOLERANCE})"]
    return []


def check_refusal(check: RefusalCheck, answer: str) -> list[str]:
    text = normalize(answer)
    failures = []
    if not _REFUSAL.search(text):
        failures.append("answer does not say the question can't be answered")
    for name in check.mention:
        if _first_position(text, name) is None:
            failures.append(f"answer does not mention {name!r}")
    return failures


# ---- tools and arguments ----

def _lookup(args: Any, dotted: str) -> tuple[bool, Any]:
    current = args
    for key in dotted.split("."):
        if not isinstance(current, dict) or key not in current:
            return False, None
        current = current[key]
    return True, current


def _satisfies(actual: Any, expected: Any) -> bool:
    if isinstance(expected, dict) and set(expected) <= {"min", "max"} and expected:
        try:
            if "min" in expected and actual < expected["min"]:
                return False
            return not ("max" in expected and actual > expected["max"])
        except TypeError:
            return False
    if isinstance(expected, str) and isinstance(actual, str):
        return actual.strip().casefold() == expected.casefold()
    if isinstance(expected, bool) or isinstance(actual, bool):
        return actual is expected
    if isinstance(expected, int | float) and isinstance(actual, int | float):
        return float(actual) == float(expected)
    return bool(actual == expected)


def _parsed(args: Any) -> Any:
    if isinstance(args, str):
        try:
            return json.loads(args)
        except ValueError:
            return args
    return args


def check_args(constraint: ArgConstraint, calls: list[ToolCall]) -> str | None:
    """None when some call to the tool meets every key; otherwise why not."""
    for call in calls:
        if call.name != constraint.tool:
            continue
        args = _parsed(call.args)
        if all(found and _satisfies(actual, expected)
               for found, actual, expected in
               ((*_lookup(args, key), expected) for key, expected in constraint.match.items())):
            return None
    return (f"no {constraint.tool} call with "
            f"{json.dumps(constraint.match, sort_keys=True)}")


def _distinct(names: list[str]) -> list[str]:
    seen: list[str] = []
    for name in names:
        if name not in seen:
            seen.append(name)
    return seen


def _in_order(order: Sequence[str], called: list[str]) -> bool:
    positions = [called.index(name) for name in order if name in called]
    return len(positions) == len(order) and positions == sorted(positions)


# ---- a whole case ----

def grade(case: Case, references: dict[str, dict[str, Any]], run: RunRecord) -> Grade:
    called = _distinct([c.name for c in run.tool_calls])
    allowed = set(case.tools.required) | set(case.tools.optional)
    required = set(case.tools.required)
    arg_failures = [f for f in (check_args(c, run.tool_calls) for c in case.args) if f]

    answered = run.stop_reason == "answered" and run.answer is not None
    failures: list[str] = []
    hallucinated: list[str] = []
    if not answered:
        failures.append(f"no answer ({run.stop_reason})")
    else:
        answer = run.answer or ""
        sources = [run.question] + [json.dumps(c.result, default=str) for c in run.tool_calls]
        hallucinated = unsupported_numbers(answer, sources)
        for check in case.checks:
            if isinstance(check, NamesCheck):
                failures += check_names(check, answer, references)
            elif isinstance(check, NumbersCheck):
                failures += check_numbers(check, answer, references)
            elif isinstance(check, WinnerCheck):
                failures += check_winner(check, answer, references)
            else:
                failures += check_refusal(check, answer)
        if hallucinated:
            failures.append(f"hallucinated numbers {hallucinated}")

    return Grade(
        success=answered and not failures,
        answered=answered,
        failures=failures,
        hallucinated=hallucinated,
        tools_called=called,
        tool_true_positive=sum(1 for name in called if name in allowed),
        tool_false_positive=sum(1 for name in called if name not in allowed),
        tool_required_hit=sum(1 for name in required if name in called),
        tool_required=len(required),
        order_ok=None if case.tools.order is None else _in_order(case.tools.order, called),
        args_satisfied=len(case.args) - len(arg_failures),
        args_total=len(case.args),
        arg_failures=arg_failures,
    )
