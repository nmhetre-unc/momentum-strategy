"""The Ollama client, the API client's error shape, and the agent's settings."""

import json

import httpx2
import pytest

from qbt_agent.api_client import ApiError
from qbt_agent.ollama import OllamaClient, OllamaError
from qbt_agent.settings import AgentSettings
from qbt_agent.tools import Toolbox


def ollama(handler) -> OllamaClient:
    return OllamaClient("http://ollama.test", "qwen3:4b", num_ctx=4096,
                        transport=httpx2.MockTransport(handler))


def test_chat_sends_tools_and_returns_the_message():
    sent = []
    message = {"role": "assistant", "content": "",
               "tool_calls": [{"function": {"name": "list_strategies", "arguments": {}}}]}

    def handler(request):
        sent.append((request.url.path, json.loads(request.content)))
        return httpx2.Response(200, json={"model": "qwen3:4b", "message": message,
                                          "done": True, "done_reason": "stop",
                                          "prompt_eval_count": 1200, "eval_count": 25,
                                          "eval_duration": 9_500_000_000,
                                          "prompt_eval_duration": 80_000_000,
                                          "load_duration": 12_000_000,
                                          "total_duration": 9_700_000_000})

    tools = Toolbox.schemas()
    reply = ollama(handler).chat([{"role": "user", "content": "hi"}], tools)
    assert reply.message == message
    assert reply.done_reason == "stop"
    assert reply.usage() == {"prompt_eval_count": 1200, "eval_count": 25,
                             "eval_duration": 9_500_000_000,
                             "prompt_eval_duration": 80_000_000, "load_duration": 12_000_000,
                             "total_duration": 9_700_000_000}
    [(path, payload)] = sent
    assert path == "/api/chat"
    assert payload == {"model": "qwen3:4b", "messages": [{"role": "user", "content": "hi"}],
                       "tools": tools, "stream": False, "think": False, "keep_alive": "30m",
                       "options": {"temperature": 0, "num_predict": 512,
                                   "repeat_penalty": 1.15, "num_ctx": 4096}}


def test_chat_error_status():
    def handler(request):
        return httpx2.Response(404, json={"error": "model 'qwen3:4b' not found"})
    with pytest.raises(OllamaError, match="404: model 'qwen3:4b' not found"):
        ollama(handler).chat([], [])


def test_chat_unreachable():
    def handler(request):
        raise httpx2.ConnectError("refused", request=request)
    with pytest.raises(OllamaError, match="ollama pull qwen3:4b"):
        ollama(handler).chat([], [])


def test_chat_reply_without_a_message():
    with pytest.raises(OllamaError, match="no message"):
        ollama(lambda request: httpx2.Response(200, json={"done": True})).chat([], [])


def test_api_error_message():
    error = ApiError(422, "Validation error", "2 invalid fields",
                     [{"loc": ["body", "params", "short_window"], "msg": "too small"},
                      {"loc": ["body"], "msg": "bad"}])
    assert str(error) == ("Validation error (HTTP 422): 2 invalid fields; "
                          "params.short_window: too small; body: bad")


def test_settings_defaults():
    settings = AgentSettings.from_env({})
    assert settings.model == "qwen3:4b-instruct-2507-q4_K_M"
    assert settings.ollama_url == "http://localhost:11434"
    assert settings.api_url == "http://localhost:8000"
    assert settings.trace_dir == "results/agent/traces"
    assert settings.keep_alive == "30m"


@pytest.mark.parametrize("value", ["30m", "1h", "1h30m", "-1", "0", "300", "2.5s"])
def test_settings_keep_alive(value):
    assert AgentSettings.from_env({"QBT_AGENT_KEEP_ALIVE": value}).keep_alive == value


def test_settings_from_env():
    settings = AgentSettings.from_env({
        "QBT_AGENT_MODEL": "llama3.2:3b", "QBT_AGENT_API_URL": "http://api:8000",
        "QBT_AGENT_BACKTEST_TIMEOUT": "30", "QBT_AGENT_NUM_CTX": "4096",
        "QBT_AGENT_POLL_SECONDS": "0.5", "QBT_AGENT_TRACE_DIR": "/tmp/t"})
    assert (settings.model, settings.api_url, settings.backtest_timeout_seconds,
            settings.num_ctx, settings.poll_seconds, settings.trace_dir) == (
        "llama3.2:3b", "http://api:8000", 30.0, 4096, 0.5, "/tmp/t")


@pytest.mark.parametrize(("name", "value"), [("QBT_AGENT_BACKTEST_TIMEOUT", "0"),
                                             ("QBT_AGENT_NUM_CTX", "lots"),
                                             ("QBT_AGENT_KEEP_ALIVE", "forever"),
                                             ("QBT_AGENT_KEEP_ALIVE", "30 m"),
                                             ("QBT_AGENT_KEEP_ALIVE", "")])
def test_settings_reject_bad_values(name, value):
    with pytest.raises(ValueError, match=name):
        AgentSettings.from_env({name: value})
