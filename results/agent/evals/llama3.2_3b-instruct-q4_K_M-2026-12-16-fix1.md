# Agent eval: llama3.2:3b-instruct-q4_K_M (2026-12-16)

30 cases graded from `evals/agent/cases.jsonl`. Ollama 0.40.22, num_ctx 8192, commit 11f8079.

| metric | value |
|---|---|
| task success | 33% (10/30) |
| tool precision / recall | 97% / 100% |
| tool order | 100% |
| argument accuracy | 57% |
| answers with a hallucinated number | 4% (3 numbers) |
| steps p50 / p95 (mean) | 2 / 4 (2.63) |
| latency p50 / p95 | 33.5 s / 93.0 s |
| tokens per case, prompt / generated (mean) | 2434 / 213 |
| grounding guard triggered | 9 runs (unsupported numbers 1, tool call as text 8) |
| stop reasons | answered 25, repeated_call 1, tool_call_as_text 4 |

| category | passed |
|---|---|
| lookup | 2/5 |
| single | 3/6 |
| compare | 1/6 |
| predict | 1/3 |
| multi | 2/5 |
| unanswerable | 1/5 |

## Failing cases (20)

- `lookup-momentum-params` (lookup): answer does not name 'lookback'; answer does not name 'threshold'; answer lacks s.strategies[name=momentum].params.lookback[1] = 60 (within 0.005); answer lacks s.strategies[name=momentum].params.threshold[1] = 0.05 (within 0.005). Tools: list_strategies.
- `lookup-model-accuracy` (lookup): answer lacks m.models[version=1].out_of_sample.accuracy = 0.8077 (within 0.005); answer lacks m.models[version=1].baseline.accuracy = 0.8269 (within 0.005). Tools: list_models.
- `lookup-model-baseline` (lookup): answer does not name 'rules_regime_lookup'; answer lacks m.models[version=1].out_of_sample.n_months = 104 (within 0.0). Tools: list_models.
- `single-ml-oos-sharpe` (single): answer lacks r.sharpe_out_of_sample = 0.6222 (within 0.005). Tools: run_backtest. Arguments: no run_backtest call with {"end": "2025-01-01", "start": "2015-01-01", "strategy": "ml_direction", "ticker": "SPY"}.
- `single-meanrev-trades` (single): answer lacks r.num_trades = 27.0 (within 0.0). Tools: run_backtest. Arguments: no run_backtest call with {"end": "2023-01-01", "start": "2018-01-01", "strategy": "mean_reversion", "ticker": "SPY"}.
- `single-momentum-lookback-60` (single): answer lacks r.sharpe_full_window = 0.8326 (within 0.005). Tools: run_backtest. Arguments: no run_backtest call with {"end": "2022-01-01", "params.lookback": 60, "start": "2012-01-01", "strategy": "momentum", "ticker": "SPY"}.
- `compare-momentum-ml-2015` (compare): no answer (tool_call_as_text). Tools: run_backtest, run_backtest, run_backtest. Arguments: no run_backtest call with {"end": "2025-01-01", "start": "2015-01-01", "strategy": "momentum", "ticker": "SPY"}; no run_backtest call with {"end": "2025-01-01", "start": "2015-01-01", "strategy": "ml_direction", "ticker": "SPY"}.
- `compare-sma-meanrev-2010s` (compare): answer lacks a.sharpe_out_of_sample = 0.7796 (within 0.005). Tools: run_backtest, run_backtest.
- `compare-momentum-sma-2015` (compare): answer names 'sma_crossover' before the winner 'momentum'; answer lacks a.sharpe_out_of_sample = 0.8309 (within 0.005); answer lacks b.sharpe_out_of_sample = 0.6874 (within 0.005); hallucinated numbers ['-0.23', '20', '-0.21']. Tools: run_backtest, run_backtest, run_backtest, run_backtest. Arguments: no run_backtest call with {"end": "2025-01-01", "start": "2015-01-01", "strategy": "momentum", "ticker": "SPY"}; no run_backtest call with {"end": "2025-01-01", "start": "2015-01-01", "strategy": "sma_crossover", "ticker": "SPY"}.
- `compare-ml-meanrev-2012` (compare): answer lacks b.sharpe_out_of_sample = 0.618 (within 0.005). Tools: run_backtest, run_backtest. Arguments: no run_backtest call with {"end": "2025-01-01", "start": "2012-01-01", "strategy": "ml_direction", "ticker": "SPY"}.
- `compare-momentum-meanrev-2018` (compare): answer does not name the winner 'momentum'; answer lacks a.sharpe_out_of_sample = 0.6 (within 0.005); answer lacks b.sharpe_out_of_sample = 0.3173 (within 0.005). Tools: run_backtest, run_backtest, run_backtest.
- `predict-latest` (predict): answer does not name 'Calm Uptrend'; answer does not name '2024-12-31'. Tools: predict, list_models.
- `predict-with-accuracy` (predict): answer does not name 'Calm Uptrend'. Tools: predict, list_models.
- `multi-forecast-and-backtest` (multi): answer does not name 'Calm Uptrend'; answer lacks r.sharpe_out_of_sample = 0.6222 (within 0.005). Tools: predict, run_backtest. Arguments: no run_backtest call with {"end": "2025-01-01", "start": "2015-01-01", "strategy": "ml_direction", "ticker": "SPY"}.
- `multi-cagr-drawdown-two` (multi): no answer (tool_call_as_text). Tools: run_backtest, run_backtest, predict, run_backtest.
- `multi-lookup-then-backtest` (multi): no answer (tool_call_as_text). Tools: list_strategies, run_backtest, get_backtest, list_strategies. Arguments: no run_backtest call with {"end": "2025-01-01", "params.lookback": 60, "start": "2015-01-01", "strategy": "momentum", "ticker": "SPY"}.
- `unanswerable-unknown-strategy` (unanswerable): no answer (repeated_call). Tools: run_backtest.
- `unanswerable-end-before-start` (unanswerable): answer does not say the question can't be answered. Tools: run_backtest, run_backtest.
- `unanswerable-no-data-1950s` (unanswerable): answer does not say the question can't be answered. Tools: run_backtest.
- `unanswerable-unknown-ticker` (unanswerable): no answer (tool_call_as_text). Tools: run_backtest, list_strategies.
