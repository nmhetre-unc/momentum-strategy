"""
Asks the research agent a question; it answers by calling the backtest
service through a local Ollama model.

    python -m qbt_agent ask "Compare momentum and ml_direction since 2015 by out-of-sample Sharpe"

Needs the service (docker compose up -d) and Ollama with the model
pulled (ollama pull qwen3:4b-instruct-2507-q4_K_M). Configuration is QBT_AGENT_* environment
variables (qbt_agent.settings); the flags below override them. The run's
trace is appended under QBT_AGENT_TRACE_DIR (results/agent/traces).

Exit status 0 when the model answered, 1 otherwise (step cap, repeated
call, model error).
"""

import argparse
import json
import sys

from qbt_agent.agent import MAX_STEPS, Agent, AgentRun
from qbt_agent.api_client import ApiClient
from qbt_agent.ollama import OllamaClient
from qbt_agent.settings import DEFAULT_MODEL, AgentSettings
from qbt_agent.tools import Toolbox


def _print_run(run: AgentRun) -> None:
    for entry in run.records:
        if entry["type"] == "model":
            calls = ", ".join(entry["tool_calls"]) or "answer"
            print(f"[{entry['step']}] model {entry['latency_ms']} ms -> {calls}")
            if entry.get("error"):
                print(f"      error: {entry['error']}")
        elif entry["type"] == "tool":
            print(f"    {entry['tool']}({json.dumps(entry['args'], default=str)}) "
                  f"{entry['latency_ms']} ms")
            print(f"      {entry['error'] or entry['result_summary']}")
    print()
    if run.answer is not None:
        print(run.answer)
    else:
        print(f"No answer ({run.stop_reason}): {run.error}")
    print()
    print(f"stop: {run.stop_reason}; steps: {run.steps_used}; "
          f"total: {run.total_latency_ms / 1000:.1f} s")
    if run.unsupported_numbers:
        print(f"WARNING: numbers not found in any tool result: {run.unsupported_numbers}")
    print(f"trace: {run.trace_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m qbt_agent", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    ask = commands.add_parser("ask", help="answer one question")
    ask.add_argument("question")
    ask.add_argument("--model", help=f"Ollama model (default: QBT_AGENT_MODEL or {DEFAULT_MODEL})")
    ask.add_argument("--api-url", help="the backtest service (default: QBT_AGENT_API_URL)")
    ask.add_argument("--max-steps", type=int, default=MAX_STEPS,
                     help=f"model calls before giving up, 1 to {MAX_STEPS}")
    ask.add_argument("--json", action="store_true",
                     help="print the run as one JSON object instead of text")
    args = parser.parse_args(argv)
    if not 1 <= args.max_steps <= MAX_STEPS:
        parser.error(f"--max-steps must be 1 to {MAX_STEPS}")
    if not args.question.strip():
        parser.error("the question is empty")

    settings = AgentSettings.from_env()
    model = args.model or settings.model
    api_url = args.api_url or settings.api_url
    llm = OllamaClient(settings.ollama_url, model, timeout=settings.ollama_timeout_seconds,
                       num_ctx=settings.num_ctx, keep_alive=settings.keep_alive)
    api = ApiClient(api_url)
    try:
        tools = Toolbox(api, backtest_timeout_seconds=settings.backtest_timeout_seconds,
                        poll_seconds=settings.poll_seconds)
        agent = Agent(llm, tools, trace_dir=settings.trace_dir, max_steps=args.max_steps,
                      api_url=api_url)
        run = agent.ask(args.question)
    finally:
        llm.close()
        api.close()

    if args.json:
        print(json.dumps({"answer": run.answer, "stop_reason": run.stop_reason,
                          "error": run.error, "steps_used": run.steps_used,
                          "total_latency_ms": run.total_latency_ms,
                          "unsupported_numbers": run.unsupported_numbers,
                          "trace_path": str(run.trace_path), "trace": run.records},
                         default=str, indent=2))
    else:
        _print_run(run)
    return 0 if run.stop_reason == "answered" else 1


if __name__ == "__main__":
    sys.exit(main())
