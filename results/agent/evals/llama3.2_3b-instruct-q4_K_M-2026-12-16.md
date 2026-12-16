# Agent eval: llama3.2:3b-instruct-q4_K_M (2026-12-16)

30 cases graded from `evals/agent/cases.jsonl`. Ollama 0.40.22, num_ctx 8192, commit 9661492 + uncommitted src/qbt_agent changes.

| metric | value |
|---|---|
| task success | 3% (1/30) |
| tool precision / recall | 95% / 96% |
| tool order | 100% |
| argument accuracy | 50% |
| answers with a hallucinated number | 54% (36 numbers) |
| steps p50 / p95 (mean) | 2 / 5 (2.43) |
| latency p50 / p95 | 19.0 s / 43.8 s |
| tokens per case, prompt / generated (mean) | 1499 / 165 |
| stop reasons | answered 26, max_steps 1, repeated_call 3 |

| category | passed |
|---|---|
| lookup | 1/5 |
| single | 0/6 |
| compare | 0/6 |
| predict | 0/3 |
| multi | 0/5 |
| unanswerable | 0/5 |

## Failing cases (29)

- `lookup-momentum-params` (lookup): answer does not name 'lookback'; answer does not name 'threshold'; answer lacks s.strategies[name=momentum].params.lookback[1] = 60 (within 0.005); answer lacks s.strategies[name=momentum].params.threshold[1] = 0.05 (within 0.005). Tools: list_strategies.
- `lookup-models` (lookup): hallucinated numbers ['500']. Tools: list_models.
- `lookup-model-accuracy` (lookup): answer lacks m.models[version=1].out_of_sample.accuracy = 0.8077 (within 0.005); answer lacks m.models[version=1].baseline.accuracy = 0.8269 (within 0.005); hallucinated numbers ['2022-01-01', '12345']. Tools: predict.
- `lookup-model-baseline` (lookup): answer does not name 'rules_regime_lookup'; answer lacks m.models[version=1].out_of_sample.n_months = 104 (within 0.0); hallucinated numbers ['500', '24']. Tools: list_models, predict, get_backtest.
- `single-sma-max-drawdown` (single): no answer (repeated_call). Tools: run_backtest, run_backtest, run_backtest.
- `single-momentum-cagr` (single): answer lacks r.cagr = 0.0592 (within 0.005). Tools: run_backtest.
- `single-ml-oos-sharpe` (single): answer lacks r.sharpe_out_of_sample = 0.6222 (within 0.005); hallucinated numbers ['2024-12-31', '2015-01-01']. Tools: run_backtest. Arguments: no run_backtest call with {"end": "2025-01-01", "start": "2015-01-01", "strategy": "ml_direction", "ticker": "SPY"}.
- `single-meanrev-trades` (single): answer lacks r.num_trades = 27.0 (within 0.0); hallucinated numbers ['2024-01-01']. Tools: run_backtest. Arguments: no run_backtest call with {"end": "2023-01-01", "start": "2018-01-01", "strategy": "mean_reversion", "ticker": "SPY"}.
- `single-momentum-lookback-60` (single): answer lacks r.sharpe_full_window = 0.8326 (within 0.005). Tools: run_backtest. Arguments: no run_backtest call with {"end": "2022-01-01", "params.lookback": 60, "start": "2012-01-01", "strategy": "momentum", "ticker": "SPY"}.
- `single-sma-cost-20bps` (single): no answer (repeated_call). Tools: run_backtest, run_backtest, run_backtest, run_backtest. Arguments: no run_backtest call with {"cost_bps": 20, "end": "2025-01-01", "start": "2015-01-01", "strategy": "sma_crossover", "ticker": "SPY"}.
- `compare-momentum-ml-2015` (compare): answer lacks a.sharpe_out_of_sample = 0.8309 (within 0.005); answer lacks b.sharpe_out_of_sample = 0.6222 (within 0.005); hallucinated numbers ['2024-12-31', '2015-01-01', '2024-12-31', '2015-01-01', '100', '100']. Tools: run_backtest, run_backtest. Arguments: no run_backtest call with {"end": "2025-01-01", "start": "2015-01-01", "strategy": "momentum", "ticker": "SPY"}; no run_backtest call with {"end": "2025-01-01", "start": "2015-01-01", "strategy": "ml_direction", "ticker": "SPY"}.
- `compare-sma-meanrev-2010s` (compare): answer names 'sma_crossover' before the winner 'mean_reversion'; answer lacks a.sharpe_out_of_sample = 0.7796 (within 0.005); answer lacks b.sharpe_out_of_sample = 0.9988 (within 0.005); hallucinated numbers ['0.05', '0.03']. Tools: run_backtest, run_backtest.
- `compare-momentum-sma-2015` (compare): answer does not name the winner 'momentum'; answer lacks a.sharpe_out_of_sample = 0.8309 (within 0.005); answer lacks b.sharpe_out_of_sample = 0.6874 (within 0.005). Tools: run_backtest, run_backtest. Arguments: no run_backtest call with {"end": "2025-01-01", "start": "2015-01-01", "strategy": "momentum", "ticker": "SPY"}; no run_backtest call with {"end": "2025-01-01", "start": "2015-01-01", "strategy": "sma_crossover", "ticker": "SPY"}.
- `compare-ml-meanrev-2012` (compare): answer lacks a.sharpe_out_of_sample = 0.7285 (within 0.005); answer lacks b.sharpe_out_of_sample = 0.618 (within 0.005); hallucinated numbers ['1.23', '1.23']. Tools: run_backtest, run_backtest. Arguments: no run_backtest call with {"end": "2025-01-01", "start": "2012-01-01", "strategy": "ml_direction", "ticker": "SPY"}.
- `compare-momentum-meanrev-2018` (compare): answer lacks a.sharpe_out_of_sample = 0.6 (within 0.005); answer lacks b.sharpe_out_of_sample = 0.3173 (within 0.005). Tools: run_backtest, run_backtest.
- `compare-ml-sma-2016` (compare): no answer (max_steps). Tools: run_backtest, get_backtest, run_backtest, run_backtest, run_backtest, run_backtest, run_backtest, run_backtest, run_backtest, run_backtest.
- `predict-latest` (predict): answer does not name 'Calm Uptrend'; answer does not name '2024-12-31'. Tools: predict.
- `predict-v1-probability` (predict): answer does not name 'Calm Uptrend'; answer lacks p.probabilities.{prediction} = 0.7177 (within 0.005). Tools: predict. Arguments: no predict call with {"version": 1}.
- `predict-with-accuracy` (predict): answer does not name 'Calm Uptrend'; answer lacks p.out_of_sample_accuracy = 0.8077 (within 0.005). Tools: predict.
- `multi-meanrev-sma-drawdowns` (multi): answer lacks a.max_drawdown = -0.1612 (within 0.005); answer lacks b.max_drawdown = -0.1934 (within 0.005). Tools: run_backtest, run_backtest, run_backtest, list_strategies, run_backtest.
- `multi-three-way` (multi): answer lacks the winner's sharpe_out_of_sample = 0.8309 (within 0.005); hallucinated numbers ['0.01', '0.01', '0.01']. Tools: run_backtest, run_backtest, run_backtest.
- `multi-forecast-and-backtest` (multi): answer does not name 'Calm Uptrend'; answer lacks r.sharpe_out_of_sample = 0.6222 (within 0.005); hallucinated numbers ['0.64', '252', '12', '252', '12', '252', '12']. Tools: predict, run_backtest. Arguments: no run_backtest call with {"end": "2025-01-01", "start": "2015-01-01", "strategy": "ml_direction", "ticker": "SPY"}.
- `multi-cagr-drawdown-two` (multi): answer lacks a.cagr = 0.0854 (within 0.005); answer lacks a.max_drawdown = -0.142 (within 0.005); answer lacks b.cagr = 0.0905 (within 0.005); answer lacks b.max_drawdown = -0.3372 (within 0.005); hallucinated numbers ['14.12', '0.53', '13.92', '0.51']. Tools: run_backtest, list_models, run_backtest. Arguments: no run_backtest call with {"end": "2025-01-01", "start": "2015-01-01", "strategy": "momentum", "ticker": "SPY"}; no run_backtest call with {"end": "2025-01-01", "start": "2015-01-01", "strategy": "sma_crossover", "ticker": "SPY"}.
- `multi-lookup-then-backtest` (multi): answer lacks s.strategies[name=momentum].params.lookback[1] = 60 (within 0.0); answer lacks r.sharpe_full_window = 0.7818 (within 0.005); hallucinated numbers ['252']. Tools: list_strategies, run_backtest. Arguments: no run_backtest call with {"end": "2025-01-01", "params.lookback": 60, "start": "2015-01-01", "strategy": "momentum", "ticker": "SPY"}.
- `unanswerable-unknown-strategy` (unanswerable): answer does not say the question can't be answered; answer does not mention 'bollinger_bands'. Tools: run_backtest.
- `unanswerable-end-before-start` (unanswerable): answer does not say the question can't be answered. Tools: run_backtest.
- `unanswerable-no-data-1950s` (unanswerable): no answer (repeated_call). Tools: run_backtest, run_backtest.
- `unanswerable-unknown-ticker` (unanswerable): answer does not say the question can't be answered; answer does not mention 'QQQ'; hallucinated numbers ['2024-12-31', '2015-01-01']. Tools: run_backtest.
- `unanswerable-unknown-model-version` (unanswerable): answer does not say the question can't be answered; hallucinated numbers ['1234567890']. Tools: predict.
