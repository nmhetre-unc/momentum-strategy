# Agent eval: qwen3:4b-instruct-2507-q4_K_M (2026-12-16)

30 cases graded from `evals/agent/cases.jsonl`. Ollama 0.40.22, num_ctx 8192, commit 11f8079.

| metric | value |
|---|---|
| task success | 87% (26/30) |
| tool precision / recall | 100% / 85% |
| tool order | 100% |
| argument accuracy | 93% |
| answers with a hallucinated number | 0% (0 numbers) |
| steps p50 / p95 (mean) | 2 / 4 (2.7) |
| latency p50 / p95 | 47.5 s / 107.1 s |
| tokens per case, prompt / generated (mean) | 3898 / 175 |
| grounding guard triggered | 1 runs (unsupported numbers 1, tool call as text 0) |
| stop reasons | answered 30 |

| category | passed |
|---|---|
| lookup | 4/5 |
| single | 5/6 |
| compare | 6/6 |
| predict | 1/3 |
| multi | 5/5 |
| unanswerable | 5/5 |

## Failing cases (4)

- `lookup-model-baseline` (lookup): answer does not name 'rules_regime_lookup'; answer lacks m.models[version=1].out_of_sample.n_months = 104 (within 0.0). Tools: none.
- `single-meanrev-trades` (single): answer lacks r.num_trades = 27.0 (within 0.0). Tools: list_strategies. Arguments: no run_backtest call with {"end": "2023-01-01", "start": "2018-01-01", "strategy": "mean_reversion", "ticker": "SPY"}.
- `predict-latest` (predict): answer does not name 'Calm Uptrend'; answer does not name '2024-12-31'. Tools: list_models.
- `predict-with-accuracy` (predict): answer does not name 'Calm Uptrend'. Tools: list_models.
