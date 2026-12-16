# Eval changelog

Two kinds of entry. **Case changes**: changes to `cases.jsonl` after a
result was recorded. A stored run is regraded offline against the new
cases (its tool results and references are in the run file) rather than
rerun; the run file's `regraded` list and its markdown summary record
when and why. **Fix rounds**: changes to the agent, measured by a full
rerun of every case on each model against the stored baseline. Newest
first.

## 2026-12-16: fix round 1 (agent changes; cases unchanged)

Agent changes in commit 11f8079. The rule for every fix: it must be
general, never keyed to a case's wording. `cases.jsonl` was not edited
(sha256 `f49b9ffa…`, the same file the regraded baselines are graded
against). Results: `results/agent/evals/<model>-2026-12-16-fix1.{json,md}`,
next to the baselines `<model>-2026-12-16.{json,md}`.

### What changed

1. **Predict labelling.** `list_models` and `predict` return the model's
   target as `target_description` (was `predicts`, which read like a
   forecast), and `list_models` adds a note that it is not a forecast.
   The tool descriptions and a system-prompt line say `predict` is the
   only tool that forecasts.
2. **Winner decided by the agent, not the model.** After every
   successful backtest, the agent ranks the backtests run so far that
   share ticker, window and costs by out-of-sample Sharpe and adds the
   ranking and `highest_sharpe_out_of_sample` (a list on a tie) to the
   tool result. The prompt says to take the winner from it. Chosen over
   a separate compare tool because the model already runs the backtests
   it needs, and a 4B model is reliable at copying a name but not at
   comparing two decimals (the baseline named the loser first in
   `compare-momentum-ml-2015`).
3. **Parameter names in `run_backtest`'s schema.** See the regression
   below: the names and limits of each strategy's parameters are in the
   `params` field's description text, generated from the service's
   request models, ending "Set only values the question states; omit the
   rest to use the defaults."
4. **Grounding guard.** Before an answer is accepted, the agent checks
   it for numbers that are in no tool result, and for a tool call
   written as text (`{"name": "<tool>", …}`). Either gives one corrective
   retry, at most once per run and only if a step is left. A second text
   call stops the run (`tool_call_as_text`); unsupported numbers after
   the retry are accepted and still counted as hallucinated. Each
   trigger is a `guard` record in the trace and counted in the report.
5. **Numeric strings.** A quoted number (`"20"`) in a field whose schema
   type is number or integer (including each strategy's parameters) is
   converted before validation; an integer field takes only integral
   values. Nothing else is coerced: validation is as strict as before.

The eval runner also became crash-safe: each graded case is appended to
`<name>.partial.jsonl`, and `--resume` runs only the unfinished cases
(refused if the model, cases file, `num_ctx` or commit differ). `--tag`
names a run so it doesn't overwrite a baseline.

### The fix-3 regression and its correction

The first version of fix 3 exposed each parameter as a typed schema
property of `params`. A run with it (stopped after 17 of 30 qwen3 cases
when Claude Code's low-memory reaper killed the process; no results file
was kept) passed **9 of 17** cases against **15 of 17** for the baseline
on the same cases. qwen3 filled in parameters the question never stated
in 11 of its 18 `run_backtest` calls, so the backtests ran with
non-default settings and their numbers didn't match the references. The
corrected version keeps the names and limits in description text only
(the typed properties are still used internally, for fix 5). In the full
fix1 run, qwen3 set `params` in 3 calls: the two questions that state a
lookback, and one that put `cost_bps` inside `params` (rejected, then
retried correctly).

### Before and after

Both models, all 30 cases, one run each at temperature 0, Ollama 0.40.22,
num_ctx 8192, CPU only. "Before" is the E2 baseline (qwen3 regraded for
`multi-three-way`, above). One run per case, so a one- or two-case
difference is not established beyond run-to-run variation.

| metric | qwen3 4B before | qwen3 4B after | llama3.2 3B before | llama3.2 3B after |
|---|---|---|---|---|
| task success | 23/30 (77%) | **26/30 (87%)** | 1/30 (3%) | **10/30 (33%)** |
| tool precision / recall | 100% / 81% | 100% / 85% | 95% / 96% | 97% / 100% |
| tool order (1 case sets one) | 0/1 | 1/1 | 1/1 | 1/1 |
| argument accuracy | 89% | 93% | 50% | 57% |
| answers with a hallucinated number | 3% (1 number) | 0% | 54% (36 numbers) | 4% (3 numbers) |
| runs that answered | 30 | 30 | 26 | 25 |
| steps, mean | 2.27 | 2.70 | 2.43 | 2.63 |
| prompt tokens per case, mean | 2,569 | 3,898 | 1,499 | 2,434 |
| latency p50 / p95 | 44.3 s / 108.0 s | 47.5 s / 107.1 s | 19.0 s / 43.8 s | 33.5 s / 93.0 s |
| grounding guard triggered | — | 1 run (unsupported numbers 1, text call 0) | — | 9 runs (unsupported numbers 1, text call 8) |

| category | qwen3 before | qwen3 after | llama3.2 before | llama3.2 after |
|---|---|---|---|---|
| lookup (5) | 5 | 4 | 1 | 2 |
| single (6) | 5 | 5 | 0 | 3 |
| compare (6) | 5 | 6 | 0 | 1 |
| predict (3) | 0 | 1 | 0 | 1 |
| multi (5) | 3 | 5 | 0 | 2 |
| unanswerable (5) | 5 | 5 | 0 | 1 |

**qwen3: 5 fixed, 2 regressed.**

- Fixed: `single-momentum-lookback-60` (now passes `{"lookback": 60}`,
  fix 3), `compare-momentum-ml-2015` (winner taken from the ranking,
  fix 2), `predict-v1-probability` and `multi-forecast-and-backtest`
  (now call `predict` after `list_models`, fix 1),
  `multi-lookup-then-backtest` (the first answer invented a Sharpe of
  0.873948 without running the backtest; the guard's retry made it run
  the backtest and quote the real number: the only guard trigger, and
  it succeeded).
- Regressed: `lookup-model-baseline` (answered without calling any tool,
  saying it had no information about model version 1) and
  `single-meanrev-trades` (called `list_strategies` instead of
  `run_backtest`, then said no tool reports trade counts). Both declined
  without calling the tool that has the answer, and with no numbers in
  the answer the guard can't catch it. Not diagnosed; the new prompt
  lines are the likely cause.
- Still failing: `predict-latest` and `predict-with-accuracy`. Asked for
  the *latest* model's forecast, qwen3 calls only `list_models` and
  describes the model, despite fix 1. It calls `predict` only when the
  question names a version or also asks for a backtest. **Predict: 1/3.**
- Cost: the ranking and the longer `params` description add prompt
  tokens (mean 2,569 → 3,898), and p50 latency rose from 44.3 s to
  47.5 s.

**llama3.2: 1 → 10, still not usable.** Coercion removed the baseline's
main failure: 52 calls rejected for numbers sent as strings became
none. Its remaining failures are different ones that
general fixes here don't cover:

- `params` sent as a string holding a Python dict
  (`"{'lookback': 30}"`, 10 rejected calls) or nested under the
  strategy's name; parameters the question never stated (13 of its
  `run_backtest` calls set `params`).
- An inclusive end date (`2024-12-31` for "since 2015", where the
  schema says `end` is exclusive), so the window differs from the
  reference's.
- Tool calls written as text: 8 guard triggers, and none of those runs
  passed after the retry (4 stopped with `tool_call_as_text`, 4 answered
  wrongly).

Its hallucination rate fell from 54% to 4% of answers, partly because
fewer runs end in an answer (25 against 26) and four end in a stop
instead.

## 2026-12-16: `multi-three-way` asks only for the winner

The question asks which of momentum, sma_crossover and mean_reversion had
the highest out-of-sample Sharpe; it does not ask for the other two. The
case required all three Sharpe ratios, so an answer that named the right
winner with its Sharpe still failed. It now requires the winner, named
first, and the winner's own Sharpe (a winner check with
`quote_value: true`; the winner is still decided by the reference
backtests at run time, not written into the case).

Effect on recorded baselines:

- `qwen3:4b-instruct-2507-q4_K_M`, 2026-12-16: regraded, no rerun.
  `multi-three-way` now passes, so the baseline is **23/30** (was 22/30).
  No other case's grade changed.
- `llama3.2:3b-instruct-q4_K_M`, 2026-12-16: its first run was invalid
  (29/30 stopped by a false `context_full`, fixed in the agent the same
  day) and was replaced by a full rerun with these cases.
