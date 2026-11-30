# Sector Momentum Strategy: Streamlit App

Interactive version of the sector momentum backtest from our Financial Modeling group assignment (Nova SBE).
Change the number of sectors held, the momentum lookback, whether the most recent month is skipped, the transaction costs, the cash filter or the
evaluation window, and see the resulting performance against SPY and an equal-weight sector portfolio.

**Live app:** <https://sector-momentum-app-h8uwjgjfxbgpzxmmbp8yfk.streamlit.app/>  
**Source code:** <https://github.com/Mou2110/sector-momentum-app>

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The prices are downloaded from Yahoo Finance at start-up (no data files in the repository) and cached,
so changing a setting does not trigger a new download.

To check that the app reproduces the notebook results with the default settings:

```bash
python check_consistency.py
```

## The strategy in five lines

1. Universe: the 9 Select Sector SPDR ETFs (XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY); benchmarks SPY and an equal-weight portfolio of the 9 sectors (rebalanced monthly).
2. Signal: 12-1 momentum, the return from month end t-12 to t-1 (lookback adjustable; skipping the most recent month can be switched off in the app, which uses the return up to month end t instead).
3. At each month end t the sectors are ranked and the top 3 are bought with equal weights and held during month t+1 (no look-ahead).
4. Optional cash filter: a selected sector with negative momentum is replaced by cash earning the 3-month T-bill rate (^IRX).
5. Transaction costs: turnover (from drifted to new target weights) x cost in bps / 10,000, subtracted from the monthly return; trades into and out of cash are free. The same rule is applied to the equal-weight benchmark (monthly rebalancing back to 1/9), which the app shows gross and net; SPY is buy-and-hold without costs.

## Calculation conventions

- Data: daily adjusted closes (`auto_adjust=True`), last trading day of each month, monthly simple returns. Sample 1999-01-01 to 2026-10-31; strategy returns Feb 2000 to Oct 2026 (321 months) with the default lookback.
- Risk-free rate: ^IRX yield at the previous month end / 100 / 12.
- Portfolios are built from simple returns. All performance measures use log returns `ln(1 + R)` (also for the risk-free rate).
- Annualization: mean x 12, volatility x sqrt(12), Sharpe = 12 x mean(excess) / (sqrt(12) x std(excess)), alpha x 12, beta not annualized, information ratio = 12 x mean(r - SPY) / (sqrt(12) x std(r - SPY)).
- Cumulative wealth = `exp(cumsum(log returns))`, starting at 1 one month before the first return. Max drawdown uses a high-water mark that includes this starting value.
- Annual turnover = 12 x average monthly turnover; annual cost drag = 12 x average monthly cost.
- The start-year option cuts all series to the same window after the full backtest has been computed.

## Files

| File | Content |
|---|---|
| `app.py` | Streamlit app (settings, key figures, current portfolio, interactive Altair charts, tables) |
| `strategy.py` | Data download, strategy, transaction costs and performance measures, copied from the notebook |
| `check_consistency.py` | Runs the default backtest and prints the results next to the notebook values |
| `requirements.txt` | Python dependencies |

## Note on AI assistance

The app was built with AI coding assistance (Claude Code). The strategy, cost and metric functions are copied
unchanged from our notebook, and the app's default results were checked against the notebook with
`check_consistency.py`.

*Past performance is not indicative of future results.*
