# Eval cases changelog

Changes to `cases.jsonl` after a result was recorded. A stored run is
regraded offline against the new cases (its tool results and references
are in the run file) rather than rerun; the run file's `regraded` list
and its markdown summary record when and why.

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
