"""
Eval cases: one JSON object per line of a .jsonl file
(evals/agent/cases.jsonl), validated here before anything runs.

    {"id": "compare-momentum-ml-2015", "category": "compare",
     "question": "Which had the higher out-of-sample Sharpe on SPY since 2015, ...?",
     "tools": {"required": ["run_backtest"], "optional": ["list_strategies"],
               "order": null},
     "args": [{"tool": "run_backtest", "match": {"strategy": "momentum",
               "start": "2015-01-01", "end": "2025-01-01"}}],
     "reference": {"mom": {"tool": "run_backtest", "args": {...}}, ...},
     "checks": [{"type": "winner", "field": "sharpe_out_of_sample",
                 "candidates": {"momentum": "mom", "ml_direction": "ml"}}]}

`reference` names tool calls the runner makes itself, without the model,
before the case runs: the expected values come from them, so nothing in
the file goes stale when the data or a metric changes, and an agent that
runs the wrong dates is graded against the right ones. A Value picks one
field of a reference result by path (graders.resolve).

`expect_error` lists calls that must fail when made directly: an
unanswerable case is checked to really be unanswerable before the model
is asked.

Checks (all must pass):
  names     each name (a literal, or a Value) appears in the answer
  numbers   each Value appears in the answer within `tolerance`
  winner    the candidate whose reference `field` is highest (or lowest)
            is the first candidate the answer names (and, with
            quote_value, the answer quotes the winner's value)
  refusal   the answer says the question can't be answered (and names
            each of `mention`); with no hallucinated number, as always

Matching is case-insensitive and treats "_" and "-" as spaces.
"""

from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from qbt_agent.tools import TOOL_SPECS

CATEGORIES = ("lookup", "single", "compare", "predict", "multi", "unanswerable")
DEFAULT_CASES = Path("evals/agent/cases.jsonl")

ToolName = Literal["list_strategies", "run_backtest", "get_backtest", "list_models", "predict"]
assert set(ToolName.__args__) == set(TOOL_SPECS)  # type: ignore[attr-defined]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ToolExpect(_Strict):
    required: list[ToolName] = []
    optional: list[ToolName] = []
    # The required tools' first calls must come in this order (others may
    # come between). None: any order.
    order: list[ToolName] | None = None

    @model_validator(mode="after")
    def _consistent(self) -> "ToolExpect":
        if set(self.required) & set(self.optional):
            raise ValueError("a tool is both required and optional")
        if self.order is not None and not set(self.order) <= set(self.required):
            raise ValueError("order may only list required tools")
        return self


class ArgConstraint(_Strict):
    """Some call to `tool` must have every `match` key: a value (equal; strings
    case-insensitive) or {"min": x, "max": y} (inclusive; ISO dates compare
    as strings). Dotted keys reach into objects: "params.lookback"."""
    tool: ToolName
    match: dict[str, Any]


class RefCall(_Strict):
    tool: ToolName
    args: dict[str, Any] = {}


class Value(_Strict):
    ref: str
    path: str


class NamesCheck(_Strict):
    type: Literal["names"]
    names: list[str | Value]


class NumbersCheck(_Strict):
    type: Literal["numbers"]
    values: list[Value]
    # Absolute, in the value's own units; a percent in the answer is
    # divided by 100 first (0.3389 matches "33.9%").
    tolerance: float = Field(default=0.005, ge=0)


class WinnerCheck(_Strict):
    type: Literal["winner"]
    field: str
    candidates: dict[str, str]   # name as the answer would give it -> reference label
    higher: bool = True
    # The answer must also quote the winner's `field` (within 0.005).
    quote_value: bool = False


class RefusalCheck(_Strict):
    type: Literal["refusal"]
    mention: list[str] = []


Check = Annotated[NamesCheck | NumbersCheck | WinnerCheck | RefusalCheck,
                  Field(discriminator="type")]


class Case(_Strict):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    category: Literal["lookup", "single", "compare", "predict", "multi", "unanswerable"]
    question: str = Field(min_length=1)
    tools: ToolExpect
    args: list[ArgConstraint] = []
    reference: dict[str, RefCall] = {}
    expect_error: list[RefCall] = []
    checks: list[Check] = Field(min_length=1)
    note: str | None = None

    @model_validator(mode="after")
    def _references_exist(self) -> "Case":
        used: set[str] = set()
        for check in self.checks:
            if isinstance(check, NamesCheck):
                used |= {n.ref for n in check.names if isinstance(n, Value)}
            elif isinstance(check, NumbersCheck):
                used |= {v.ref for v in check.values}
            elif isinstance(check, WinnerCheck):
                if len(check.candidates) < 2:
                    raise ValueError("a winner check needs two or more candidates")
                used |= set(check.candidates.values())
        missing = used - set(self.reference)
        if missing:
            raise ValueError(f"checks use undefined references {sorted(missing)}")
        refusal = any(isinstance(c, RefusalCheck) for c in self.checks)
        if refusal != (self.category == "unanswerable"):
            raise ValueError("refusal checks belong to, and only to, unanswerable cases")
        if self.category == "unanswerable" and not self.expect_error:
            raise ValueError("an unanswerable case must list the call(s) expected to fail")
        return self


class CaseFileError(ValueError):
    pass


def load_cases(path: Path) -> list[Case]:
    cases: list[Case] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            cases.append(Case.model_validate_json(line))
        except ValidationError as exc:
            raise CaseFileError(f"{path}:{number}: {exc}") from None
    ids = [c.id for c in cases]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise CaseFileError(f"{path}: duplicate case ids {duplicates}")
    if not cases:
        raise CaseFileError(f"{path}: no cases")
    return cases
