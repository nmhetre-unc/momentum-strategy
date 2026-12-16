"""
Runs the research agent's eval cases and grades them deterministically.

    python -m qbt_agent.evals run --model qwen3:4b-instruct-2507-q4_K_M
    python -m qbt_agent.evals run --model llama3.2:3b --limit 2

Needs the backtest service and Ollama with the model pulled, as
`python -m qbt_agent ask` does (QBT_AGENT_* settings apply). Writes
results/agent/evals/<model>-<date>.json and a markdown summary next to
it; a --limit or --cases run adds a suffix so it never overwrites a full
run. Traces go under QBT_AGENT_TRACE_DIR/evals/.

Exit status 0 when every graded case passed, 1 otherwise (2 for usage
errors), so a CI job could gate on it.
"""

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

import httpx2

from qbt_agent.evals.cases import DEFAULT_CASES, CaseFileError, load_cases
from qbt_agent.evals.runner import run_evals, safe_name
from qbt_agent.ollama import OllamaError
from qbt_agent.settings import AgentSettings

OUT_DIR = Path("results/agent/evals")


def main(argv: list[str] | None = None, *,
         ollama_transport: httpx2.BaseTransport | None = None,
         api_transport: httpx2.BaseTransport | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m qbt_agent.evals", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run and grade the cases")
    run.add_argument("--model", help="Ollama model (default: QBT_AGENT_MODEL or the agent's)")
    run.add_argument("--cases", type=Path, default=DEFAULT_CASES,
                     help=f"a cases .jsonl file (default {DEFAULT_CASES})")
    run.add_argument("--limit", type=int, help="run only the first N cases")
    run.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    try:
        cases = load_cases(args.cases)
    except (OSError, CaseFileError) as exc:
        parser.error(str(exc))
    if args.limit is not None:
        cases = cases[:args.limit]

    settings = AgentSettings.from_env()
    model = args.model or settings.model
    stem = f"{safe_name(model)}-{datetime.now(UTC):%Y-%m-%d}"
    if args.cases != DEFAULT_CASES:
        stem += f"-{safe_name(args.cases.stem)}"
    if args.limit is not None:
        stem += f"-limit{args.limit}"

    try:
        report, json_path, md_path = run_evals(
            cases, model=model, settings=settings, cases_file=args.cases,
            out_dir=args.out_dir, stem=stem, ollama_transport=ollama_transport,
            api_transport=api_transport)
    except OllamaError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print()
    print(md_path.read_text(encoding="utf-8"))
    print(f"results: {json_path}")
    summary = report["summary"]
    return 0 if summary["graded"] and summary["passed"] == summary["graded"] else 1


if __name__ == "__main__":
    sys.exit(main())
