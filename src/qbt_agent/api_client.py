"""
A thin HTTP client for the backtest service. Every non-2xx response is an
RFC 9457 problem (qbt_service.api); it becomes an ApiError carrying the
problem's title, detail and, for validation problems, its errors, so a
tool can hand the model the service's own explanation.
"""

from typing import Any

import httpx2


class ApiError(Exception):
    def __init__(self, status: int | None, title: str, detail: str,
                 errors: list[dict[str, Any]] | None = None) -> None:
        self.status = status
        self.title = title
        self.detail = detail
        self.errors = errors
        super().__init__(self.message())

    def message(self) -> str:
        where = f"HTTP {self.status}" if self.status is not None else "no response"
        text = f"{self.title} ({where}): {self.detail}"
        for error in self.errors or []:
            loc = ".".join(str(part) for part in error.get("loc", []) if part != "body")
            text += f"; {loc or 'body'}: {error.get('msg')}"
        return text


class ApiClient:
    def __init__(self, base_url: str, *, timeout: float = 30.0,
                 transport: httpx2.BaseTransport | None = None) -> None:
        self._http = httpx2.Client(base_url=base_url, transport=transport, timeout=timeout)

    def close(self) -> None:
        self._http.close()

    def get(self, path: str) -> Any:
        return self._request("GET", path)

    def post(self, path: str, body: Any, headers: dict[str, str] | None = None) -> Any:
        return self._request("POST", path, json=body, headers=headers)

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx2.TransportError as exc:
            raise ApiError(None, "Service unreachable",
                           f"{method} {self._http.base_url}{path} failed: {exc}. Is the "
                           "Compose stack up (docker compose up -d)?") from exc
        if response.is_success:
            return response.json()
        try:
            problem = response.json()
        except ValueError:
            problem = {}
        if not isinstance(problem, dict):
            problem = {}
        raise ApiError(response.status_code, problem.get("title", response.reason_phrase),
                       problem.get("detail", response.text[:200]), problem.get("errors"))
