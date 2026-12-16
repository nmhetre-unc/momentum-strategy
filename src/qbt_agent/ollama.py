"""
A minimal client for Ollama's native chat endpoint (POST /api/chat) with
tool calling, over plain HTTP: no SDK, no streaming.

The reply's `message` is returned as Ollama sends it: `content`, and
`tool_calls` as [{"function": {"name": ..., "arguments": {...}}}] when
the model wants tools run. Tool results go back as {"role": "tool",
"tool_name": ..., "content": "<json>"} messages.
"""

from dataclasses import dataclass
from typing import Any

import httpx2

# Sent on every call. temperature 0: the same question and tool results
# give the same calls, which makes traces comparable. num_predict caps one
# reply (a tool call or a short answer needs far less; a runaway reply on
# a CPU costs minutes). repeat_penalty discourages a small model from
# looping on the same phrase or call.
OPTIONS: dict[str, Any] = {"temperature": 0, "num_predict": 512, "repeat_penalty": 1.15}

# How long Ollama keeps the model in memory after a call. Its default is 5
# minutes; past that the next question pays a cold load (36 s here) and
# re-reads the whole system prompt and tool schemas (~70 s on this CPU)
# instead of reusing the cached prefix.
DEFAULT_KEEP_ALIVE = "30m"


@dataclass(frozen=True)
class ChatReply:
    message: dict[str, Any]
    # "stop" when the model finished; "length" when it hit num_predict, so
    # its content is cut off and must not be taken as an answer.
    done_reason: str | None
    # Ollama's counters for this call, None if it left them out.
    # prompt_eval_count is the whole prompt, cached prefix included;
    # prompt_eval_duration is the time spent reading the part that was not
    # cached, so it, not the count, shows whether the cache was used.
    # eval_* is generation; load_duration is loading the model (near zero
    # when it was already in memory). Durations are in nanoseconds.
    prompt_eval_count: int | None = None
    eval_count: int | None = None
    eval_duration: int | None = None
    prompt_eval_duration: int | None = None
    load_duration: int | None = None
    total_duration: int | None = None

    def usage(self) -> dict[str, int | None]:
        return {"prompt_eval_count": self.prompt_eval_count, "eval_count": self.eval_count,
                "eval_duration": self.eval_duration,
                "prompt_eval_duration": self.prompt_eval_duration,
                "load_duration": self.load_duration, "total_duration": self.total_duration}


class OllamaError(Exception):
    """Ollama could not be reached or refused the request."""


class OllamaClient:
    def __init__(self, base_url: str, model: str, *, timeout: float = 600.0,
                 num_ctx: int = 8192, keep_alive: str = DEFAULT_KEEP_ALIVE,
                 transport: httpx2.BaseTransport | None = None) -> None:
        self.model = model
        self.num_ctx = num_ctx
        self.keep_alive = keep_alive
        # Connecting should be quick; generating on a CPU is not.
        self._http = httpx2.Client(base_url=base_url, transport=transport,
                                   timeout=httpx2.Timeout(timeout, connect=10.0))

    def close(self) -> None:
        self._http.close()

    def chat(self, messages: list[dict[str, Any]],
             tools: list[dict[str, Any]]) -> "ChatReply":
        """One model turn: the assistant message for `messages`, given `tools`."""
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "stream": False,
            # qwen3 thinks before answering by default; on a CPU that costs
            # minutes per turn for no gain in choosing a tool.
            "think": False,
            "keep_alive": self.keep_alive,
            # Every call sends the same options: a different num_ctx would
            # make Ollama reload the model and drop its prompt cache.
            "options": OPTIONS | {"num_ctx": self.num_ctx},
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
        body = response.json()
        message = body.get("message")
        if not isinstance(message, dict):
            raise OllamaError(f"Ollama reply has no message: {response.text[:200]}")
        return ChatReply(message=message, done_reason=body.get("done_reason"),
                         prompt_eval_count=body.get("prompt_eval_count"),
                         eval_count=body.get("eval_count"),
                         eval_duration=body.get("eval_duration"),
                         prompt_eval_duration=body.get("prompt_eval_duration"),
                         load_duration=body.get("load_duration"),
                         total_duration=body.get("total_duration"))
