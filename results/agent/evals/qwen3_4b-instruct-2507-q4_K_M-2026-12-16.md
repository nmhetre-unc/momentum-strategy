# Agent eval: qwen3:4b-instruct-2507-q4_K_M (2026-12-16)

30 cases graded from `evals/agent/cases.jsonl`. Ollama 0.40.22, num_ctx 8192, commit 9661492 + uncommitted src/qbt_agent changes.

Regraded 2026-12-16 without a rerun: multi-three-way changed to require only the winner and its Sharpe (evals/agent/CHANGELOG.md). Changed: multi-three-way.

| metric | value |
|---|---|
| task success | 77% (23/30) |
| tool precision / recall | 100% / 81% |
| tool order | 0% |
| argument accuracy | 89% |
| answers with a hallucinated number | 3% (1 numbers) |
| steps p50 / p95 (mean) | 2 / 4 (2.27) |
| latency p50 / p95 | 44.3 s / 108.0 s |
| tokens per case, prompt / generated (mean) | 2569 / 168 |
| stop reasons | answered 30 |

| category | passed |
|---|---|
| lookup | 5/5 |
| single | 5/6 |
| compare | 5/6 |
| predict | 0/3 |
| multi | 3/5 |
| unanswerable | 5/5 |

## Failing cases (7)

- `single-momentum-lookback-60` (single): answer lacks r.sharpe_full_window = 0.8326 (within 0.005). Tools: run_backtest. Arguments: no run_backtest call with {"end": "2022-01-01", "params.lookback": 60, "start": "2012-01-01", "strategy": "momentum", "ticker": "SPY"}.
- `compare-momentum-ml-2015` (compare): answer names 'ml_direction' before the winner 'momentum'. Tools: list_strategies, run_backtest, run_backtest.
- `predict-latest` (predict): answer does not name 'Calm Uptrend'; answer does not name '2024-12-31'. Tools: list_models.
- `predict-v1-probability` (predict): answer does not name 'Calm Uptrend'; answer lacks p.probabilities.{prediction} = 0.7177 (within 0.005). Tools: list_models. Arguments: no predict call with {"version": 1}.
- `predict-with-accuracy` (predict): answer does not name 'Calm Uptrend'. Tools: list_models.
- `multi-forecast-and-backtest` (multi): answer does not name 'Calm Uptrend'. Tools: list_models, run_backtest.
- `multi-lookup-then-backtest` (multi): answer lacks r.sharpe_full_window = 0.7818 (within 0.005); hallucinated numbers ['0.873948']. Tools: list_strategies. Arguments: no run_backtest call with {"end": "2025-01-01", "params.lookback": 60, "start": "2015-01-01", "strategy": "momentum", "ticker": "SPY"}.
