"""
qbt_agent.tools: each tool calls its endpoint, validates arguments with
the service's Pydantic models before sending anything, and turns every
failure into an error for the model instead of an exception.
"""

import httpx2
import pytest

from qbt.strategies import learns_from_history
from qbt_agent.sharpe import window_sharpe
from qbt_agent.tools import COERCION_SCHEMAS, TOOL_SPECS, Toolbox, coerce_numbers
from qbt_service.models import REQUEST_MODELS, SERVED_STRATEGIES, parse_request, request_hash

from .conftest import JOB_ID, problem

BACKTEST = {"strategy": "sma_crossover", "ticker": "spy", "start": "2015-01-01",
            "end": "2025-01-01"}


def accepted(status: str = "queued") -> dict:
    return {"id": JOB_ID, "status": status, "href": f"/backtests/{JOB_ID}"}


# ---- schemas ----

def test_five_tools_in_ollama_format():
    schemas = Toolbox.schemas()
    assert [s["function"]["name"] for s in schemas] == [
        "list_strategies", "run_backtest", "get_backtest", "list_models", "predict"]
    for schema in schemas:
        assert schema["type"] == "function"
        assert schema["function"]["parameters"]["type"] == "object"
        assert schema["function"]["description"]


@pytest.mark.parametrize("strategy", SERVED_STRATEGIES)
def test_run_backtest_schema_matches_the_request_models(strategy):
    params = TOOL_SPECS["run_backtest"]["parameters"]
    model = REQUEST_MODELS[strategy]
    assert params["properties"]["strategy"]["enum"] == list(SERVED_STRATEGIES)
    assert set(params["properties"]) <= set(model.model_fields)
    assert set(params["required"]) == {
        name for name, f in model.model_fields.items() if f.is_required()}


# ---- argument handling ----

def test_unknown_tool(toolbox, service):
    outcome = toolbox.call("delete_everything", {})
    assert "unknown tool" in outcome.error
    assert outcome.result == {"error": outcome.error}
    assert service.requests == []


@pytest.mark.parametrize(("arguments", "message"), [
    ("{not json", "not valid JSON"),
    ("[1, 2]", "must be a JSON object"),
    (["a"], "must be a JSON object"),
])
def test_unparseable_arguments(toolbox, service, arguments, message):
    outcome = toolbox.call("run_backtest", arguments)
    assert message in outcome.error
    assert service.requests == []


def test_arguments_as_a_json_string_and_nulls_dropped(toolbox, service):
    service.routes["GET /strategies"] = {"strategies": []}
    assert toolbox.call("list_strategies", '{"unused": null}').error is None
    assert toolbox.call("list_strategies", "").error is None
    assert toolbox.call("list_strategies", None).error is None


def test_no_argument_tools_reject_arguments(toolbox, service):
    outcome = toolbox.call("list_models", {"version": 1})
    assert "takes no arguments" in outcome.error
    assert service.requests == []


# ---- list_strategies ----

def test_list_strategies_keeps_names_first_sentences_and_limits(toolbox, service):
    service.routes["GET /strategies"] = {"strategies": [{
        "name": "sma_crossover", "family": "trend",
        "description": "Long when the short SMA is above the long one. A crude trend filter.",
        "params_schema": {"type": "object", "properties": {
            "short_window": {"type": "integer", "minimum": 5, "maximum": 100}}},
        "defaults": {"short_window": 50}, "version": 1, "schema_hash": "ab" * 32}]}
    outcome = toolbox.call("list_strategies", {})
    assert outcome.error is None
    [info] = outcome.result["strategies"]
    assert info == {"name": "sma_crossover",
                    "description": "Long when the short SMA is above the long one.",
                    "params": {"short_window": [5, 100]}}
    assert outcome.summary == "1 strategies: sma_crossover"


# ---- run_backtest ----

def test_run_backtest_polls_until_done(toolbox, service, clock, rule_run):
    service.routes["POST /backtests"] = accepted()
    service.routes[f"GET /backtests/{JOB_ID}"] = [
        rule_run.job("queued", metrics=None), rule_run.job("running", metrics=None),
        rule_run.job()]
    outcome = toolbox.call("run_backtest", BACKTEST)

    assert outcome.error is None
    assert outcome.result["status"] == "succeeded"
    assert service.paths() == ["POST /backtests"] + [f"GET /backtests/{JOB_ID}"] * 3
    assert clock.sleeps == [1, 1]
    # The body sent is the validated request with defaults filled in, and
    # the key is derived from it, so the same request reuses its job.
    sent = parse_request(service.body(0))
    assert sent == parse_request(BACKTEST)
    assert sent.ticker == "SPY"
    assert service.requests[0].headers["Idempotency-Key"] == \
        f"qbt-agent-{request_hash(sent).hex()}"


def test_run_backtest_times_out_with_the_job_id(toolbox, service, clock, rule_run):
    service.routes["POST /backtests"] = accepted()
    service.routes[f"GET /backtests/{JOB_ID}"] = rule_run.job("running", metrics=None)
    outcome = toolbox.call("run_backtest", BACKTEST)

    assert outcome.error is None
    assert outcome.result["timed_out"] is True
    assert outcome.result["job_id"] == JOB_ID
    assert outcome.result["status"] == "running"
    assert "get_backtest" in outcome.result["note"]
    assert clock.now == 10


@pytest.mark.parametrize(("change", "message"), [
    ({"strategy": "buy_the_dip"}, "does not match any of the expected tags"),
    ({"params": {"short_window": 90, "long_window": 60}},
     "short_window must be less than long_window"),
    ({"start": "2025-01-01", "end": "2015-01-01"}, "start must be before end"),
    ({"params": {"short_window": "twenty"}}, "short_window: Input should be a valid integer"),
    ({"params": {"short_window": 20.0}}, "short_window: Input should be a valid integer"),
    ({"start": "last year"}, "start: Input should be a valid date"),
    ({"ticker": "SPY; DROP"}, "ticker may contain only"),
    ({"n_boot": 10**6}, "n_boot: Input should be less than or equal to 5000"),
    ({"leverage": 3}, "leverage: Extra inputs are not permitted"),
])
def test_run_backtest_invalid_arguments_send_nothing(toolbox, service, change, message):
    outcome = toolbox.call("run_backtest", BACKTEST | change)
    assert outcome.error.startswith("invalid arguments: ")
    assert message in outcome.error
    assert service.requests == []


def test_missing_required_argument(toolbox, service):
    outcome = toolbox.call("run_backtest", {"strategy": "momentum", "ticker": "SPY"})
    assert "start: Field required" in outcome.error
    assert "end: Field required" in outcome.error


def test_service_problem_goes_back_to_the_model(toolbox, service):
    service.routes["POST /backtests"] = problem(
        422, "No price data", "No price snapshot for SPY covers [2015-01-01, 2025-01-01). "
        "Ingest one first: python -m qbt_service.ingest SPY")
    outcome = toolbox.call("run_backtest", BACKTEST)
    assert outcome.error.startswith("the service refused the request: No price data (HTTP 422)")
    assert "Ingest one first" in outcome.error


def test_validation_problem_lists_its_errors(toolbox, service):
    service.routes["POST /predict"] = problem(
        422, "Validation error", "1 invalid field",
        errors=[{"loc": ["body", "version"], "msg": "too big", "type": "x"}])
    outcome = toolbox.call("predict", {"version": 7})
    assert "version: too big" in outcome.error


def test_service_unreachable(service):
    def refuse(request):
        raise httpx2.ConnectError("connection refused", request=request)
    from qbt_agent.api_client import ApiClient
    toolbox = Toolbox(ApiClient("http://api.test", transport=httpx2.MockTransport(refuse)))
    outcome = toolbox.call("list_models", {})
    assert "Service unreachable (no response)" in outcome.error
    assert "docker compose up -d" in outcome.error


# ---- get_backtest and the two Sharpe ratios ----

def test_rule_strategy_reports_the_same_sharpe_twice(toolbox, service, rule_run):
    assert not learns_from_history(rule_run.strategy)
    service.routes[f"GET /backtests/{JOB_ID}"] = rule_run.job()
    outcome = toolbox.call("get_backtest", {"job_id": JOB_ID})

    result = outcome.result
    assert result["sharpe_full_window"] == round(rule_run.metrics["sharpe_ratio"], 4)
    assert result["sharpe_out_of_sample"] == result["sharpe_full_window"]
    assert "learns nothing" in result["sharpe_out_of_sample_basis"]
    assert service.paths() == [f"GET /backtests/{JOB_ID}"]  # no series needed


def test_learning_strategy_gets_its_out_of_sample_sharpe(toolbox, service, ml_run):
    series = ml_run.series()
    service.routes[f"GET /backtests/{JOB_ID}"] = ml_run.job()
    service.routes[f"GET /backtests/{JOB_ID}/series"] = series
    outcome = toolbox.call("get_backtest", {"job_id": JOB_ID})

    result = outcome.result
    assert outcome.error is None
    assert service.paths() == [f"GET /backtests/{JOB_ID}", f"GET /backtests/{JOB_ID}/series"]
    assert result["sharpe_full_window"] == round(ml_run.metrics["sharpe_ratio"], 4)
    assert result["sharpe_out_of_sample"] == round(
        window_sharpe(series["dates"], series["equity"], series["out_of_sample_from"]), 4)
    assert result["sharpe_out_of_sample"] != result["sharpe_full_window"]
    assert result["out_of_sample_from"] == series["out_of_sample_from"]
    assert series["out_of_sample_from"] in result["sharpe_out_of_sample_basis"]
    assert "different periods" in result["sharpe_out_of_sample_basis"]


def test_series_that_does_not_reproduce_the_metric_is_an_error(toolbox, service, ml_run,
                                                                 rule_run):
    service.routes[f"GET /backtests/{JOB_ID}"] = ml_run.job()
    service.routes[f"GET /backtests/{JOB_ID}/series"] = rule_run.series() | {
        "out_of_sample_from": ml_run.series()["out_of_sample_from"]}
    outcome = toolbox.call("get_backtest", {"job_id": JOB_ID})
    assert "does not reproduce the stored Sharpe" in outcome.error


def test_learning_strategy_without_an_out_of_sample_window(toolbox, service, ml_run):
    service.routes[f"GET /backtests/{JOB_ID}"] = ml_run.job()
    service.routes[f"GET /backtests/{JOB_ID}/series"] = ml_run.series() | {
        "out_of_sample_from": None}
    result = toolbox.call("get_backtest", {"job_id": JOB_ID}).result
    assert result["sharpe_out_of_sample"] is None
    assert "no out-of-sample days" in result["sharpe_out_of_sample_basis"]


def test_failed_job_reports_its_error(toolbox, service, rule_run):
    service.routes[f"GET /backtests/{JOB_ID}"] = rule_run.job(
        "failed", metrics=None, last_error="ValueError: need at least 2 price bars")
    outcome = toolbox.call("get_backtest", {"job_id": JOB_ID})
    assert outcome.error is None
    assert outcome.result["last_error"] == "ValueError: need at least 2 price bars"
    assert "sharpe_full_window" not in outcome.result


@pytest.mark.parametrize(("arguments", "message"), [
    ({"job_id": "42"}, "invalid arguments: Input should be a valid UUID"),
    ({}, "job_id: Field required"),
    ({"job_id": JOB_ID, "verbose": True}, "unknown argument(s) ['verbose']"),
])
def test_get_backtest_bad_arguments(toolbox, service, arguments, message):
    outcome = toolbox.call("get_backtest", arguments)
    assert message in outcome.error
    assert service.requests == []


def test_get_backtest_not_found(toolbox, service):
    service.routes[f"GET /backtests/{JOB_ID}"] = problem(
        404, "Job not found", f"There is no backtest job {JOB_ID}.")
    assert "Job not found (HTTP 404)" in toolbox.call("get_backtest", {"job_id": JOB_ID}).error


# ---- list_models and predict ----

MODEL = {
    "version": 1, "href": "/models/1", "model_type": "lightgbm", "target": "regime",
    "predicts": "SPY regime over the month after as_of",
    "out_of_sample": {"accuracy": 0.79123, "accuracy_ci": [0.7, 0.85], "n_months": 120,
                      "first_test_decision": "2014-12-31", "last_test_decision": "2024-11-29",
                      "auc": 0.8, "log_loss": 0.5, "brier": 0.3},
    "baseline": {"name": "rules_regime_lookup", "description": "...", "accuracy": 0.805,
                 "difference": -0.01377, "difference_ci": [-0.05, 0.03], "mcnemar_p": 0.6,
                 "beats": False},
    "summary": "Does not beat its baseline.",
}


def test_list_models(toolbox, service):
    service.routes["GET /models"] = {"models": [MODEL]}
    outcome = toolbox.call("list_models", {})
    [model] = outcome.result["models"]
    assert model["out_of_sample"]["accuracy"] == 0.7912
    assert model["baseline"] == {"name": "rules_regime_lookup", "accuracy": 0.805,
                                 "difference": -0.0138, "beats": False}
    assert "v1 regime acc 0.7912 vs rules_regime_lookup 0.805" in outcome.summary
    # What the model predicts is labelled as its target, not a forecast.
    assert "predicts" not in model
    assert model["target_description"] == MODEL["predicts"]
    assert "not a forecast" in outcome.result["note"]
    assert "call predict" in outcome.result["note"]


def test_list_models_empty(toolbox, service):
    service.routes["GET /models"] = {"models": []}
    assert toolbox.call("list_models", {}).result["note"] == "No model is registered."


def test_predict(toolbox, service):
    service.routes["POST /predict"] = {
        "prediction_id": 9, "created_at": "2026-12-14T12:00:00Z", "model_version": 1,
        "model_href": "/models/1", "target": "regime", "predicts": MODEL["predicts"],
        "as_of": "2024-12-31", "prediction": 2.0, "prediction_name": "bull",
        "probabilities": [{"label": 0.0, "name": "bear", "probability": 0.1},
                          {"label": 2.0, "name": "bull", "probability": 0.623456}],
        "features_sha256": "ab", "out_of_sample": MODEL["out_of_sample"],
        "baseline": MODEL["baseline"], "summary": MODEL["summary"]}
    outcome = toolbox.call("predict", {"version": 1})
    assert service.body(0) == {"version": 1}
    assert outcome.result["prediction"] == "bull"
    assert outcome.result["probabilities"] == {"bear": 0.1, "bull": 0.6235}
    assert outcome.summary == "v1 as of 2024-12-31: bull (0.6235)"
    assert outcome.result["target_description"] == MODEL["predicts"]
    toolbox.call("predict", {})
    assert service.body(1) == {"version": None}
    toolbox.call("predict", {"version": "1"})      # a quoted number is coerced
    assert service.body(2) == {"version": 1}


def test_forecast_questions_point_at_predict():
    assert "call predict for any forecast" in TOOL_SPECS["list_models"]["description"]
    assert "only tool that forecasts" in TOOL_SPECS["predict"]["description"]


def test_run_backtest_schema_names_every_strategys_parameters():
    params = TOOL_SPECS["run_backtest"]["parameters"]["properties"]["params"]
    # Described in text, not offered as slots: listed as properties, a small
    # model filled them in unasked.
    assert "properties" not in params
    text = params["description"]
    for strategy in SERVED_STRATEGIES:
        model = REQUEST_MODELS[strategy].model_fields["params"].annotation
        properties = model.model_json_schema()["properties"]
        assert f"{strategy}: " in text
        for name, spec in properties.items():
            assert f"{name} {spec['minimum']} to {spec['maximum']}" in text
            assert COERCION_SCHEMAS["run_backtest"]["properties"]["params"]["properties"][
                name]["type"] == spec["type"]
    assert "Set only values the question states" in text


@pytest.mark.parametrize(("arguments", "expected"), [
    ({"cost_bps": "20"}, {"cost_bps": 20.0}),
    ({"cost_bps": " 7.5 "}, {"cost_bps": 7.5}),
    ({"params": {"lookback": "60", "threshold": "-0.02"}},
     {"params": {"lookback": 60, "threshold": -0.02}}),
    ({"params": {"lookback": "60.0"}}, {"params": {"lookback": 60}}),
    ({"params": {"lookback": "60.5"}}, {"params": {"lookback": "60.5"}}),  # not integral
    ({"params": {"lookback": "sixty"}}, {"params": {"lookback": "sixty"}}),
    ({"ticker": "5", "start": "2015"}, {"ticker": "5", "start": "2015"}),  # string fields
    ({"cost_bps": True}, {"cost_bps": True}),
    ({"unknown": "5"}, {"unknown": "5"}),
])
def test_coerce_numbers_only_for_numeric_schema_fields(arguments, expected):
    coerced = coerce_numbers(arguments, COERCION_SCHEMAS["run_backtest"])
    assert coerced == expected
    assert type(coerced.get("cost_bps")) is type(expected.get("cost_bps"))


def test_run_backtest_sends_coerced_numbers(toolbox, service, rule_run):
    service.routes["POST /backtests"] = {"id": JOB_ID, "status": "queued",
                                         "href": f"/backtests/{JOB_ID}"}
    service.routes[f"GET /backtests/{JOB_ID}"] = rule_run.job()
    outcome = toolbox.call("run_backtest", {
        "strategy": "sma_crossover", "ticker": "SPY", "start": "2018-01-01",
        "end": "2020-04-21", "cost_bps": "10", "params": {"short_window": "20"}})
    assert outcome.error is None
    body = service.body(0)
    assert body["cost_bps"] == 10.0 and body["params"]["short_window"] == 20


@pytest.mark.parametrize(("arguments", "message"), [
    ({"version": 0}, "version: Input should be greater than or equal to 1"),
    ({"version": "one"}, "version: Input should be a valid integer"),
    ({"model": "x"}, "model: Extra inputs are not permitted"),
])
def test_predict_bad_arguments(toolbox, service, arguments, message):
    outcome = toolbox.call("predict", arguments)
    assert message in outcome.error
    assert service.requests == []
