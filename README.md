# Regime-Aware Mixture of Experts

Four stock-level MLP experts produce scores that are mixed by a date-level gate. This source package includes the original v1 trainer for reference, and the v2 workflow for point-in-time training and holdings-based evaluation.

| File | Purpose |
| --- | --- |
| `prepare_data.py`, `train.py`, `backtest.py`, `compare_factors.py` | Project entry points for preparing inputs, fitting the model, running the holdings backtest, and comparing the factor baseline. |
| `model_research/regime_moe.py` | Original architecture, market-state features, training loop, and expert and gate diagnostics. |
| `model_research/regime_moe_v2/data.py` | Checks data contracts, builds opening VWAPs, and aligns signal dates with five-day labels and label availability. |
| `model_research/regime_moe_v2/modeling.py` | Cross-sectional feature ranks, date-level routing, purged validation, and semiannual walk-forward refits. |
| `model_research/regime_moe_v2/evaluation.py` | Rank IC, score neutralization, and the five-sleeve holdings backtest with trade, cash, and position accounting. |
| `model_research/regime_moe_v2/compare_equal_factors.py` | Compares saved MoE scores with signed equal weighting of all input factors on matching stock-dates. |
| `model_research/regime_moe_v2/corrected_backtest.py` | Separate fixed-share, zero-fee ledger variant for data with the price-limit filter disabled. |

## Run with your own data

Install `requirements.txt` from this folder. Copy `config.example.json` to `config.json` and supply your paths and factor column names. The template uses 39 generic factor names. The signal panel needs `date`, `code`, `industry`, `float_market_cap`, `mcap_rank_desc`, and the configured factor columns. The default cached-price mode expects an opening-VWAP parquet with `date`, `code`, and `open5m_vwap_raw`, and a stock-profile parquet with `date`, `code`, `close`, `adj_factor`, `vol`, and `amount`. Also supply a trading calendar, stock listing dates, and a factor manifest JSON with a `date_min` entry. Check your vendor's minute-bar and volume conventions if switching to raw minute bars.

```bash
python -m pip install -r requirements.txt
python prepare_data.py --config config.json
python train.py --config config.json
python backtest.py --config config.json
```

Use the run directory printed by the workflow as `<run-dir>` in the commands below.

```bash
python compare_factors.py --config config.json
python -m model_research.regime_moe_v2.corrected_backtest --run-dir <run-dir>
python -m pytest -q test_regime_moe_v2.py
```

The training entry point fits the dynamic-gate model and writes held-out scores. The backtest entry point consumes those scores. For individual preparation stages, use `python -m model_research.regime_moe_v2 --help`. The companion comparison command estimates factor directions on fitting dates only and evaluates the signed equal-factor scores under the same ranking procedure. The original v1 implementation is included for reading the earlier gate design. Historical inputs, saved runs, and performance artifacts are excluded.
