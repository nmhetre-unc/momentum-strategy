"""
Runs the research agent's eval cases and grades them deterministically.

    python -m qbt_agent.evals run --model qwen3:4b-instruct-2507-q4_K_M
    python -m qbt_agent.evals run --model llama3.2:3b --limit 2

Needs the backtest service and Ollama with the model pulled, as
`python -m qbt_agent ask` does (QBT_AGENT_* settings apply). Writes
results/agent/evals/<model>-<date>.json and a markdown summary next to
it; a --limit or --cases run adds a suffix so it never overwrites a full
run, and --tag adds one of your choosing. Traces go under
QBT_AGENT_TRACE_DIR/evals/.

Each finished case is appended to <name>.partial.jsonl as soon as it is
graded. If a run dies, run the same command with --resume: finished
cases are kept and only the rest run. The partial file is deleted when
the full report is written.

Exit status 0 when every graded case passed, 1 otherwise (2 for usage
errors), so a CI job could gate on it.
"""

import argparse
import glob
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

import httpx2

from qbt_agent.evals.cases import DEFAULT_CASES, CaseFileError, load_cases
from qbt_agent.evals.runner import PARTIAL_SUFFIX, ResumeError, run_evals, safe_name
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
    run.add_argument("--resume", action="store_true",
                     help="continue the unfinished run with the same model, --cases, --limit "
                          "and --tag, skipping the cases it already finished")
    run.add_argument("--tag", help="a suffix for the result files, e.g. fix1, so a rerun on "
                                   "the same day does not overwrite an earlier one")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.tag is not None and not re.fullmatch(r"[A-Za-z0-9._-]+", args.tag):
        parser.error("--tag may use letters, digits, '.', '_' and '-' only")

    try:
        cases = load_cases(args.cases)
    except (OSError, CaseFileError) as exc:
        parser.error(str(exc))
    if args.limit is not None:
        cases = cases[:args.limit]

    settings = AgentSettings.from_env()
    model = args.model or settings.model
    suffix = ""
    if args.cases != DEFAULT_CASES:
        suffix += f"-{safe_name(args.cases.stem)}"
    if args.limit is not None:
        suffix += f"-limit{args.limit}"
    if args.tag:
        suffix += f"-{args.tag}"
    stem = f"{safe_name(model)}-{datetime.now(UTC):%Y-%m-%d}{suffix}"
    # An unfinished run keeps the date it started on, so look for it by
    # model and suffix rather than by today's date.
    unfinished = sorted(args.out_dir.glob(
        f"{glob.escape(safe_name(model))}-[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]"
        f"{glob.escape(suffix)}{PARTIAL_SUFFIX}"))
    if args.resume:
        if len(unfinished) > 1:
            parser.error("more than one unfinished run matches: "
                         + ", ".join(str(p) for p in unfinished) + "; delete all but one")
        if unfinished:
            stem = unfinished[0].name.removesuffix(PARTIAL_SUFFIX)
    elif unfinished and unfinished[0].name != f"{stem}{PARTIAL_SUFFIX}":
        print(f"note: an unfinished run exists ({unfinished[0]}); this starts a new one. "
              f"Use --resume to continue it instead.", file=sys.stderr)

    try:
        report, json_path, md_path = run_evals(
            cases, model=model, settings=settings, cases_file=args.cases,
            out_dir=args.out_dir, stem=stem, resume=args.resume,
            ollama_transport=ollama_transport, api_transport=api_transport)
    except ResumeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except OllamaError as exc:
        print(f"error: {exc} (finished cases are kept; rerun with --resume)", file=sys.stderr)
        return 1
    print()
    print(md_path.read_text(encoding="utf-8"))
    print(f"results: {json_path}")
    summary = report["summary"]
    return 0 if summary["graded"] and summary["passed"] == summary["graded"] else 1


if __name__ == "__main__":
    sys.exit(main())
