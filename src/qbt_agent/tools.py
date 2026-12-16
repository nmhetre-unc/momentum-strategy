"""
The agent's five tools, each a thin wrapper over one service endpoint:

    list_strategies  GET  /strategies
    run_backtest     POST /backtests, then GET /backtests/{id} until done
    get_backtest     GET  /backtests/{id}
    list_models      GET  /models
    predict          POST /predict

Arguments are validated with the service's own Pydantic models
(qbt_service.models' request adapter, qbt_service.api.PredictRequest)
before any request is sent. Bad arguments, service errors and timeouts
come back to the model as {"error": "..."} so it can correct itself;
nothing here raises into the agent loop.

What goes back to the model is a summary, not the raw response: the
strategy list as names, first sentences and parameter limits, and a
job's headline metrics. A succeeded backtest reports two Sharpe
ratios, both computed by code rather than by the model:
`sharpe_full_window` (the service's metric) and `sharpe_out_of_sample`
(qbt_agent.sharpe, over the days a learning strategy was allowed to
trade; the same number for a rule strategy, which learns nothing).
`sharpe_out_of_sample_basis` says which.
"""

import json
import re
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import TypeAdapter, ValidationError

from qbt.strategies import learns_from_history
from qbt_agent.api_client import ApiClient, ApiError
from qbt_agent.sharpe import full_window_matches, window_sharpe
from qbt_service.api import PredictRequest
from qbt_service.models import REQUEST_MODELS, SERVED_STRATEGIES, request_adapter, request_hash

DONE = ("succeeded", "failed")
# full_report() keys passed on to the model besides the Sharpe ratios.
HEADLINE_METRICS = ("cagr", "total_return", "annualized_volatility", "max_drawdown",
                    "sortino_ratio", "num_trades", "exposure", "turnover", "win_rate")
DIGITS = 4

_job_id = TypeAdapter(uuid.UUID)


class ToolError(Exception):
    """A tool could not produce a result; the message goes to the model."""


@dataclass(frozen=True)
class ToolOutcome:
    result: dict[str, Any]   # what the model sees, as JSON
    summary: str             # one line for the trace
    error: str | None = None


def _no_arguments(description: str) -> dict[str, Any]:
    return {"description": description, "parameters": {"type": "object", "properties": {}}}


def _limits(spec: dict[str, Any]) -> str:
    low, high = spec.get("minimum"), spec.get("maximum")
    if low is not None and high is not None:
        return f"{low} to {high}"
    if low is not None:
        return f">= {low}"
    return f"<= {high}" if high is not None else ""


def _param_properties() -> dict[str, dict[str, Any]]:
    """
    Every served strategy's parameters, by name, from the request models:
    type, and the strategy (or strategies) it belongs to with its limits.
    Used to coerce quoted numbers and to write params' description; not
    exposed as schema properties, because listed as slots a small model
    fills them in unasked (the first fix round: 11 of 18 backtest calls
    carried parameter values no question gave).
    """
    merged: dict[str, dict[str, Any]] = {}
    for strategy in SERVED_STRATEGIES:
        params_model = REQUEST_MODELS[strategy].model_fields["params"].annotation
        schema = params_model.model_json_schema()  # type: ignore[union-attr]
        for name, spec in schema.get("properties", {}).items():
            where = f"{strategy} {_limits(spec)}".strip()
            if name in merged:
                if merged[name]["type"] != spec.get("type"):
                    raise TypeError(f"parameter {name!r} has different types across strategies")
                merged[name]["description"] += f"; {where}"
            else:
                merged[name] = {"type": spec.get("type", "number"), "description": where}
    return merged


PARAM_PROPERTIES = _param_properties()


def _params_description() -> str:
    by_strategy: dict[str, list[str]] = {}
    for name, spec in PARAM_PROPERTIES.items():
        for owner in spec["description"].split("; "):
            strategy, _, limits = owner.partition(" ")
            by_strategy.setdefault(strategy, []).append(f"{name} {limits}".strip())
    names = "; ".join(f"{strategy}: {', '.join(params)}"
                      for strategy, params in by_strategy.items())
    return (f"Parameter names and limits: {names}. Set only values the question states; "
            f"omit the rest to use the defaults.")


# Hand-written rather than generated: the request models' discriminated
# union is far larger than a 4B model handles reliably. Kept short, because
# the schemas are part of every prompt (764 tokens before E1's trim): only
# what the model needs to pick a tool and fill its arguments. Unknown
# arguments are still rejected, by the request models (extra="forbid"), so
# the schemas need no additionalProperties. tests/agent/test_tools.py
# checks the property set and the enum against the models.
TOOL_SPECS: dict[str, dict[str, Any]] = {
    "list_strategies": _no_arguments(
        "List strategy names, descriptions and parameter limits."),
    "run_backtest": {
        "description": (
            "Run a backtest and return its metrics, including sharpe_full_window and "
            "sharpe_out_of_sample. On timeout returns a job_id for get_backtest."),
        "parameters": {
            "type": "object",
            "properties": {
                "strategy": {"type": "string", "enum": list(SERVED_STRATEGIES)},
                "ticker": {"type": "string", "description": "e.g. SPY"},
                "start": {"type": "string", "description": "YYYY-MM-DD, inclusive"},
                "end": {"type": "string", "description": "YYYY-MM-DD, exclusive"},
                "params": {"type": "object", "description": _params_description()},
                "cost_bps": {"type": "number", "description": "default 5"},
            },
            "required": ["strategy", "ticker", "start", "end"],
        },
    },
    "get_backtest": {
        "description": "Get a backtest by the job_id run_backtest returned.",
        "parameters": {"type": "object", "properties": {"job_id": {"type": "string"}},
                       "required": ["job_id"]},
    },
    "list_models": _no_arguments(
        "List registered monthly prediction models with out-of-sample accuracy. Does not "
        "forecast: call predict for any forecast or prediction."),
    "predict": {
        "description": "The only tool that forecasts: next month's prediction from a "
                       "registered model, with probabilities. Call it for any forecast or "
                       "prediction question.",
        "parameters": {"type": "object", "properties": {
            "version": {"type": "integer", "description": "omit for the latest"}}},
    },
}


_NUMERIC = re.compile(r"\s*[-+]?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?\s*")


def coerce_numbers(arguments: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
    """
    Numeric strings ("5", "-0.02") as numbers, for properties the tool's
    schema types as integer or number (nested objects too, such as params).
    Small models often quote numbers; the service's models are strict and
    would reject them. A string for an integer becomes an int only if it is
    integral ("60.0" -> 60, "60.5" stays a string and fails validation).
    Anything else is left for validation to judge.
    """
    properties = schema.get("properties", {})
    out = dict(arguments)
    for key, value in arguments.items():
        spec = properties.get(key)
        if spec is None:
            continue
        kind = spec.get("type")
        if kind == "object" and isinstance(value, dict):
            out[key] = coerce_numbers(value, spec)
        elif kind in ("integer", "number") and isinstance(value, str) \
                and _NUMERIC.fullmatch(value):
            number = float(value)
            if kind == "number":
                out[key] = number
            elif number.is_integer():
                out[key] = int(number)
    return out


# What coerce_numbers reads: the tool schemas, with params' per-parameter
# types filled in (the schema the model sees describes them in text only).
COERCION_SCHEMAS: dict[str, dict[str, Any]] = {
    name: spec["parameters"] for name, spec in TOOL_SPECS.items()}
COERCION_SCHEMAS["run_backtest"] = {
    **TOOL_SPECS["run_backtest"]["parameters"],
    "properties": {**TOOL_SPECS["run_backtest"]["parameters"]["properties"],
                   "params": {"type": "object", "properties": PARAM_PROPERTIES}}}


def _first_sentence(text: str) -> str:
    head, dot, _ = text.partition(". ")
    return head + "." if dot else text


def _round(value: Any) -> Any:
    return round(value, DIGITS) if isinstance(value, float) else value


def _validation_message(exc: ValidationError) -> str:
    parts = []
    for error in exc.errors(include_url=False):
        loc = ".".join(str(part) for part in error["loc"])
        parts.append(f"{loc}: {error['msg']}" if loc else error["msg"])
    return "invalid arguments: " + "; ".join(parts)


class Toolbox:
    def __init__(self, api: ApiClient, *, backtest_timeout_seconds: float = 300.0,
                 poll_seconds: float = 1.0, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.api = api
        self.backtest_timeout_seconds = backtest_timeout_seconds
        self.poll_seconds = poll_seconds
        self._sleep = sleep
        self._clock = clock
        self._handlers: dict[str, Callable[[dict[str, Any]], ToolOutcome]] = {
            "list_strategies": self.list_strategies,
            "run_backtest": self.run_backtest,
            "get_backtest": self.get_backtest,
            "list_models": self.list_models,
            "predict": self.predict,
        }

    @staticmethod
    def schemas() -> list[dict[str, Any]]:
        """The tools in Ollama's (OpenAI-style) function format."""
        return [{"type": "function", "function": {"name": name, **spec}}
                for name, spec in TOOL_SPECS.items()]

    def call(self, name: str, arguments: Any) -> ToolOutcome:
        """Runs tool `name`; every failure becomes an outcome with `error` set."""
        try:
            handler = self._handlers.get(name)
            if handler is None:
                raise ToolError(f"unknown tool {name!r}; available: {sorted(self._handlers)}")
            return handler(coerce_numbers(self._arguments(arguments), COERCION_SCHEMAS[name]))
        except ValidationError as exc:
            message = _validation_message(exc)
        except ApiError as exc:
            message = f"the service refused the request: {exc.message()}"
        except ToolError as exc:
            message = str(exc)
        return ToolOutcome(result={"error": message}, summary=f"error: {message}",
                           error=message)

    @staticmethod
    def _arguments(arguments: Any) -> dict[str, Any]:
        """
        The call's arguments as a dict. Ollama sends an object; some models
        send a JSON string instead. Null values are dropped: small models
        often send `"params": null` for "use the defaults".
        """
        if arguments is None or arguments == "":
            arguments = {}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError as exc:
                raise ToolError(f"arguments are not valid JSON: {exc}") from None
        if not isinstance(arguments, dict):
            raise ToolError(f"arguments must be a JSON object, got {type(arguments).__name__}")
        return {key: value for key, value in arguments.items() if value is not None}

    @staticmethod
    def _no_arguments(arguments: dict[str, Any]) -> None:
        if arguments:
            raise ToolError(f"this tool takes no arguments, got {sorted(arguments)}")

    # ---- the tools ----

    def list_strategies(self, arguments: dict[str, Any]) -> ToolOutcome:
        self._no_arguments(arguments)
        body = self.api.get("/strategies")
        # Name, the description's first sentence and each parameter's
        # limits: this result is re-sent on every later call, so it is cut to
        # what choosing a strategy and its params needs (495 tokens before
        # E1's trim). Omitted params take the service's defaults.
        strategies = []
        for info in body["strategies"]:
            properties = info.get("params_schema", {}).get("properties", {})
            strategies.append({
                "name": info["name"],
                "description": _first_sentence(info["description"]),
                "params": {name: [spec.get("minimum"), spec.get("maximum")]
                           for name, spec in properties.items()},
            })
        names = ", ".join(s["name"] for s in strategies)
        return ToolOutcome(result={"strategies": strategies},
                           summary=f"{len(strategies)} strategies: {names}")

    def run_backtest(self, arguments: dict[str, Any]) -> ToolOutcome:
        # validate_json, not validate_python: the service parses a JSON body,
        # so dates arrive as strings and the strict int/float rules apply
        # exactly as they would there.
        request = request_adapter.validate_json(json.dumps(arguments))
        # The same request always gets the same key, so asking twice reuses
        # the first job (the service replays it) instead of queuing another.
        key = f"qbt-agent-{request_hash(request).hex()}"
        accepted = self.api.post("/backtests", request.model_dump(mode="json"),
                                 headers={"Idempotency-Key": key})
        job_id = accepted["id"]
        deadline = self._clock() + self.backtest_timeout_seconds
        job = self.api.get(f"/backtests/{job_id}")
        while job["status"] not in DONE:
            if self._clock() >= deadline:
                return ToolOutcome(
                    result={"job_id": job_id, "status": job["status"], "timed_out": True,
                            "note": f"Still {job['status']} after "
                                    f"{self.backtest_timeout_seconds:g} s. Call get_backtest "
                                    f"with this job_id to check again."},
                    summary=f"job {job_id} still {job['status']} after "
                            f"{self.backtest_timeout_seconds:g} s (timed out)")
            self._sleep(self.poll_seconds)
            job = self.api.get(f"/backtests/{job_id}")
        return self._job_outcome(job)

    def get_backtest(self, arguments: dict[str, Any]) -> ToolOutcome:
        unknown = set(arguments) - {"job_id"}
        if unknown:
            raise ToolError(f"unknown argument(s) {sorted(unknown)}; get_backtest takes job_id")
        if "job_id" not in arguments:
            raise ToolError("invalid arguments: job_id: Field required")
        job_id = _job_id.validate_python(arguments["job_id"])
        return self._job_outcome(self.api.get(f"/backtests/{job_id}"))

    def list_models(self, arguments: dict[str, Any]) -> ToolOutcome:
        self._no_arguments(arguments)
        body = self.api.get("/models")
        models = [{
            "version": m["version"],
            "target": m["target"],
            "model_type": m["model_type"],
            # What the model predicts (its target), not a forecast.
            "target_description": m["predicts"],
            "out_of_sample": {key: _round(m["out_of_sample"][key]) for key in
                              ("accuracy", "n_months", "first_test_decision",
                               "last_test_decision")},
            "baseline": {key: _round(m["baseline"][key])
                         for key in ("name", "accuracy", "difference", "beats")},
            "summary": m["summary"],
        } for m in body["models"]]
        if not models:
            return ToolOutcome(result={"models": [], "note": "No model is registered."},
                               summary="0 models")
        note = ("target_description says what each model predicts; it is not a forecast. "
                "For a forecast, call predict.")
        lines = [f"v{m['version']} {m['target']} acc {m['out_of_sample']['accuracy']} vs "
                 f"{m['baseline']['name']} {m['baseline']['accuracy']}" for m in models]
        return ToolOutcome(result={"models": models, "note": note},
                           summary=f"{len(models)} models: " + "; ".join(lines))

    def predict(self, arguments: dict[str, Any]) -> ToolOutcome:
        request = PredictRequest.model_validate_json(json.dumps(arguments))
        body = self.api.post("/predict", request.model_dump(mode="json"))
        result = {
            "model_version": body["model_version"],
            "target": body["target"],
            "target_description": body["predicts"],
            "as_of": body["as_of"],
            "prediction": body["prediction_name"],
            "probabilities": {p["name"]: _round(p["probability"])
                              for p in body["probabilities"]},
            "out_of_sample_accuracy": _round(body["out_of_sample"]["accuracy"]),
            "baseline": {key: _round(body["baseline"][key])
                         for key in ("name", "accuracy", "beats")},
            "summary": body["summary"],
        }
        top = result["probabilities"][result["prediction"]]
        return ToolOutcome(result=result,
                           summary=f"v{result['model_version']} as of {result['as_of']}: "
                                   f"{result['prediction']} ({top})")

    # ---- a job, for the model ----

    def _job_outcome(self, job: dict[str, Any]) -> ToolOutcome:
        request = job["request"]
        result: dict[str, Any] = {
            "job_id": job["id"],
            "status": job["status"],
            "strategy": request["strategy"],
            "strategy_version": job["strategy_version"],
            "ticker": request["ticker"],
            "start": request["start"],
            "end_exclusive": request["end"],
            "params": request["params"],
            "cost_bps": request["cost_bps"],
        }
        if job["status"] == "failed":
            result["last_error"] = job["last_error"]
            return ToolOutcome(result=result,
                               summary=f"job {job['id']} failed: {job['last_error']}")
        if job["status"] != "succeeded":
            result["attempts"] = job["attempts"]
            return ToolOutcome(result=result, summary=f"job {job['id']} {job['status']}")

        metrics = job["metrics"] or {}
        result |= self._sharpes(job, metrics)
        result |= {name: _round(metrics.get(name)) for name in HEADLINE_METRICS}
        result["n_days"] = (job.get("result") or {}).get("n_days")
        return ToolOutcome(
            result=result,
            summary=f"job {job['id']} succeeded: {request['strategy']} sharpe full "
                    f"{result['sharpe_full_window']}, out of sample "
                    f"{result['sharpe_out_of_sample']}")

    def _sharpes(self, job: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
        full = metrics.get("sharpe_ratio")
        out: dict[str, Any] = {
            "sharpe_full_window": _round(full),
            "sharpe_ci_full_window": [_round(metrics.get("sharpe_ci_low")),
                                      _round(metrics.get("sharpe_ci_high"))],
        }
        strategy = job["request"]["strategy"]
        if not learns_from_history(strategy):
            return out | {
                "sharpe_out_of_sample": _round(full),
                "out_of_sample_from": job["request"]["start"],
                "sharpe_out_of_sample_basis": (
                    "Same as sharpe_full_window: this strategy is a fixed rule that learns "
                    "nothing from the data, so every day of the window is out of sample."),
            }

        series = self.api.get(f"/backtests/{job['id']}/series")
        start = series["out_of_sample_from"]
        if full is not None and not full_window_matches(series["dates"], series["equity"],
                                                        full):
            raise ToolError(
                f"job {job['id']}: the stored series does not reproduce the stored Sharpe "
                f"({full}); not reporting an out-of-sample Sharpe from it")
        if start is None:
            return out | {
                "sharpe_out_of_sample": None,
                "out_of_sample_from": None,
                "sharpe_out_of_sample_basis": (
                    "None: this strategy learns from history but the window leaves it no "
                    "out-of-sample days. Use a longer window."),
            }
        n_flat = sum(1 for day in series["dates"] if day < start)
        return out | {
            "sharpe_out_of_sample": _round(window_sharpe(series["dates"], series["equity"],
                                                         start)),
            "out_of_sample_from": start,
            "sharpe_out_of_sample_basis": (
                f"From {start}, this strategy's first out-of-sample day, to the end of the "
                f"window. It learns from the {n_flat} trading days before {start} and holds no "
                f"position on them, so sharpe_full_window understates it; compare "
                f"sharpe_out_of_sample. A rule strategy's sharpe_out_of_sample covers its "
                f"whole window, so the two cover different periods; say so when comparing. "
                f"The confidence interval covers the full window only."),
        }
