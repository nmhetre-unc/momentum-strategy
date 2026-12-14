"""
Fakes for the agent tests: no network, no database, no Ollama.

FakeService answers the backtest service's routes from canned JSON
through httpx2.MockTransport and records every request, so a test can
assert both what a tool returned and what it sent (or that it sent
nothing). Job and series bodies come from a real qbt.runner.run on a
synthetic price frame, so their metrics and equity agree the way the
service's do.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx2
import numpy as np
import pandas as pd
import pytest

from qbt.runner import run
from qbt.strategies import default_params, out_of_sample_from
from qbt_agent.api_client import ApiClient
from qbt_agent.tools import Toolbox

JOB_ID = "6f1c2a7e-0d4b-4c35-9b8e-2f6a1d3c5e70"
Handler = Callable[[httpx2.Request], httpx2.Response]


def price_frame(periods: int = 600, seed: int = 0) -> pd.DataFrame:
    """The synthetic frame tests/test_out_of_sample_from.py uses."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2018-01-01", periods=periods)
    close = 100 * np.cumprod(1 + rng.normal(0.0004, 0.012, periods))
    return pd.DataFrame({
        "Close": close,
        "High": close * (1 + rng.uniform(0, 0.01, periods)),
        "Low": close * (1 - rng.uniform(0, 0.01, periods)),
        "Open": close * (1 + rng.normal(0, 0.004, periods)),
        "Volume": rng.integers(10**6, 10**8, periods),
    }, index=pd.DatetimeIndex(days.to_numpy(), name="Date").as_unit("us"))


@dataclass(frozen=True)
class RunFixture:
    """A real run of `strategy` as the service would store and serve it."""
    strategy: str
    frame: pd.DataFrame
    result: pd.DataFrame
    metrics: dict[str, float]
    out_of_sample_from: pd.Timestamp | None

    def request(self) -> dict[str, Any]:
        return {"strategy": self.strategy, "params": default_params(self.strategy),
                "ticker": "SPY", "start": str(self.frame.index[0].date()),
                "end": str((self.frame.index[-1] + pd.Timedelta(days=1)).date()),
                "cost_bps": 5.0, "n_boot": 0, "seed": 0}

    def job(self, status: str = "succeeded", **overrides: Any) -> dict[str, Any]:
        done = status == "succeeded"
        return {
            "id": JOB_ID, "status": status, "attempts": 1, "max_attempts": 3,
            "created_at": "2026-12-14T12:00:00Z", "run_after": "2026-12-14T12:00:00Z",
            "started_at": None, "heartbeat_at": None, "finished_at": None,
            "last_error": None, "request": self.request(), "price_series_id": 1,
            "strategy_version": 1,
            "metrics": self.metrics if done else None,
            "result": {"n_days": len(self.result)} if done else None,
        } | overrides

    def series(self) -> dict[str, Any]:
        start = self.out_of_sample_from
        return {
            "job_id": JOB_ID, "strategy": self.strategy, "strategy_version": 1,
            "dates": [str(d.date()) for d in self.result.index],
            "equity": self.result["equity"].tolist(),
            "drawdown": [0.0] * len(self.result),
            "position": self.result["position"].tolist(),
            "out_of_sample_from": None if start is None else str(start.date()),
        }


def make_run(strategy: str) -> RunFixture:
    frame = price_frame()
    params = default_params(strategy)
    out = run(frame, strategy, params, cost_bps=5.0)
    return RunFixture(strategy, frame, out.result, out.metrics,
                      out_of_sample_from(strategy, frame, params))


@pytest.fixture(scope="session")
def ml_run() -> RunFixture:
    return make_run("ml_direction")


@pytest.fixture(scope="session")
def rule_run() -> RunFixture:
    return make_run("sma_crossover")


@dataclass
class FakeService:
    """Routes "METHOD /path" to a handler, a JSON body, or a list of bodies served in turn."""
    routes: dict[str, Any] = field(default_factory=dict)
    requests: list[httpx2.Request] = field(default_factory=list)

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        route = self.routes.get(f"{request.method} {request.url.path}")
        if route is None:
            return problem(404, "Not Found", f"no fake route for {request.url.path}")
        if callable(route):
            return route(request)
        if isinstance(route, list):
            route = route.pop(0) if len(route) > 1 else route[0]
        return route if isinstance(route, httpx2.Response) else httpx2.Response(200, json=route)

    def paths(self) -> list[str]:
        return [f"{r.method} {r.url.path}" for r in self.requests]

    def body(self, index: int) -> Any:
        return json.loads(self.requests[index].content)


def problem(status: int, title: str, detail: str, **extra: Any) -> httpx2.Response:
    return httpx2.Response(status, json={"type": "/problems/x", "title": title,
                                         "status": status, "detail": detail} | extra,
                           headers={"Content-Type": "application/problem+json"})


@dataclass
class FakeClock:
    now: float = 0.0
    sleeps: list[float] = field(default_factory=list)

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def service() -> FakeService:
    return FakeService()


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def toolbox(service: FakeService, clock: FakeClock) -> Toolbox:
    api = ApiClient("http://api.test", transport=httpx2.MockTransport(service))
    return Toolbox(api, backtest_timeout_seconds=10, poll_seconds=1,
                   sleep=clock.sleep, clock=clock)
