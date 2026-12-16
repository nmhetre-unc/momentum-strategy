"""
Agent configuration, read from environment variables only, like the
service's (qbt_service.settings).

    QBT_AGENT_MODEL               Ollama model name (default DEFAULT_MODEL below)
    QBT_AGENT_OLLAMA_URL          Ollama server (default http://localhost:11434)
    QBT_AGENT_API_URL             the backtest service (default http://localhost:8000)
    QBT_AGENT_OLLAMA_TIMEOUT      seconds to wait for one model reply (default 600: a
                                  4B model on CPU can take minutes on a long context)
    QBT_AGENT_BACKTEST_TIMEOUT    seconds run_backtest polls a job before handing back its
                                  job_id for get_backtest (default 300)
    QBT_AGENT_POLL_SECONDS        run_backtest's poll interval (default 1)
    QBT_AGENT_NUM_CTX             the model's context window in tokens (default 8192,
                                  which fits a 4B model in ~7.6 GB of RAM; 4096 was no
                                  faster on CPU and halves the headroom, see
                                  results/agent/latency.json)
    QBT_AGENT_KEEP_ALIVE          how long Ollama keeps the model loaded after a call, as
                                  Ollama takes it: "30m", "1h", "-1" (forever), "0"
                                  (unload at once) (default 30m)
    QBT_AGENT_TRACE_DIR           where traces are appended as JSONL (default
                                  results/agent/traces, relative to the working directory)
"""

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass

from qbt_agent.ollama import DEFAULT_KEEP_ALIVE
from qbt_service.settings import _parse_positive

# Qwen3 4B Instruct 2507, 4-bit: a non-thinking model. The plain qwen3:4b
# tag is the thinking-only 2507 build, which ignores think=false, writes
# its reasoning into the reply and used up num_predict before calling a
# tool (the F2 live run).
DEFAULT_MODEL = "qwen3:4b-instruct-2507-q4_K_M"

# A Go duration Ollama accepts (or a bare number of seconds); -1 means never unload.
_KEEP_ALIVE = re.compile(r"-1|\d+(\.\d+)?(ns|us|µs|ms|s|m|h)?(\d+(\.\d+)?(ns|us|µs|ms|s|m|h))*")


@dataclass(frozen=True)
class AgentSettings:
    model: str = DEFAULT_MODEL
    ollama_url: str = "http://localhost:11434"
    api_url: str = "http://localhost:8000"
    ollama_timeout_seconds: float = 600.0
    backtest_timeout_seconds: float = 300.0
    poll_seconds: float = 1.0
    num_ctx: int = 8192
    keep_alive: str = DEFAULT_KEEP_ALIVE
    trace_dir: str = "results/agent/traces"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "AgentSettings":
        env = os.environ if env is None else env
        kwargs: dict = {}
        strings = {
            "model": "QBT_AGENT_MODEL",
            "ollama_url": "QBT_AGENT_OLLAMA_URL",
            "api_url": "QBT_AGENT_API_URL",
            "trace_dir": "QBT_AGENT_TRACE_DIR",
        }
        for attr, name in strings.items():
            if env.get(name):
                kwargs[attr] = env[name]
        floats = {
            "ollama_timeout_seconds": "QBT_AGENT_OLLAMA_TIMEOUT",
            "backtest_timeout_seconds": "QBT_AGENT_BACKTEST_TIMEOUT",
            "poll_seconds": "QBT_AGENT_POLL_SECONDS",
        }
        for attr, name in floats.items():
            if name in env:
                kwargs[attr] = _parse_positive(name, env[name], float)
        if "QBT_AGENT_KEEP_ALIVE" in env:
            value = env["QBT_AGENT_KEEP_ALIVE"].strip()
            if not _KEEP_ALIVE.fullmatch(value):
                raise ValueError(f"QBT_AGENT_KEEP_ALIVE must be a duration such as 30m, 1h, "
                                 f"-1 or 0, got {value!r}")
            kwargs["keep_alive"] = value
        if "QBT_AGENT_NUM_CTX" in env:
            kwargs["num_ctx"] = int(_parse_positive("QBT_AGENT_NUM_CTX",
                                                    env["QBT_AGENT_NUM_CTX"], int))
        return cls(**kwargs)
