"""
A minimal client for Ollama's native chat endpoint (POST /api/chat) with
tool calling, over plain HTTP: no SDK, no streaming.

The reply's `message` is returned as Ollama sends it: `content`, and
`tool_calls` as [{"function": {"name": ..., "arguments": {...}}}] when
the model wants tools run. Tool results go back as {"role": "tool",
"tool_name": ..., "content": "<json>"} messages.
"""

from typing import Any

import httpx2


class OllamaError(Exception):
    """Ollama could not be reached or refused the request."""


class OllamaClient:
    def __init__(self, base_url: str, model: str, *, timeout: float = 600.0,
                 num_ctx: int = 8192, transport: httpx2.BaseTransport | None = None) -> None:
        self.model = model
        self.num_ctx = num_ctx
        # Connecting should be quick; generating on a CPU is not.
        self._http = httpx2.Client(base_url=base_url, transport=transport,
                                   timeout=httpx2.Timeout(timeout, connect=10.0))

    def close(self) -> None:
        self._http.close()

    def chat(self, messages: list[dict[str, Any]],
             tools: list[dict[str, Any]]) -> dict[str, Any]:
        """One model turn: the assistant message for `messages`, given `tools`."""
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "stream": False,
            # qwen3 thinks before answering by default; on a CPU that costs
            # minutes per turn for no gain in choosing a tool.
            "think": False,
            # Deterministic decoding: the same question and tool results
            # give the same calls, which makes traces comparable.
            "options": {"temperature": 0, "num_ctx": self.num_ctx},
        }
        try:
            response = self._http.post("/api/chat", json=payload)
        except httpx2.TransportError as exc:
            raise OllamaError(
                f"Ollama is not reachable at {self._http.base_url} ({exc}). "
                f"Start it with `ollama serve` and pull the model: ollama pull {self.model}"
            ) from exc
        if response.status_code != 200:
            try:
                detail = response.json().get("error", response.text)
            except ValueError:
                detail = response.text
            raise OllamaError(f"Ollama returned {response.status_code}: {detail}")
        message = response.json().get("message")
        if not isinstance(message, dict):
            raise OllamaError(f"Ollama reply has no message: {response.text[:200]}")
        return message
