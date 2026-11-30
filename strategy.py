"""Sector momentum strategy: data loading, backtest, transaction costs and performance measures.

The strategy, cost and metric functions are copied unchanged from our Colab notebook
(Parts 1, 2 and 4). Only two small helpers were added for the app:
`load_prices` (download) and `run_backtest` (runs the notebook steps in order).
"""
import numpy as np
import pandas as pd
import yfinance as yf

# ===== Parameters (Part 1) =====
START_DATE = "1999-01-01"     # first day of price data (the 9 sector ETFs started trading in December 1998)
END_DATE   = "2026-10-31"     # last day of the sample (inclusive)

TICKERS = {
    "XLB": "Materials",
    "XLE": "Energy",
    "XLF": "Financials",
    "XLI": "Industrials",
    "XLK": "Technology",
    "XLP": "Consumer Staples",
    "XLU": "Utilities",
    "XLV": "Health Care",
    "XLY": "Consumer Discretionary",
}
BENCHMARK = "SPY"        # market benchmark (S&P 500)
RF_TICKER = "^IRX"       # 13 week (3 month) US T-bill yield, in % per year

# Strategy parameters (baseline)
N_TOP    = 3             # number of sectors held
LOOKBACK = 12            # momentum formation period in months
SKIP     = 1             # most recent month skipped (classic "12 minus 1" momentum)
COST_BPS = 10            # transaction cost per trade in basis points

# ASSUMPTION: PERIODS is used by the Part 2 metric functions but not defined in the
# reference code we received. Monthly data -> 12 periods per year.
PERIODS = 12


# ===== Data download (Part 1) =====
def load_prices(start=START_DATE, end=END_DATE):
    """Download daily adjusted closes from Yahoo Finance (sector ETFs, SPY and ^IRX)."""
    end_exclusive = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    tickers = list(TICKERS) + [BENCHMARK, RF_TICKER]

    raw = yf.download(tickers, start=start, end=end_exclusive, interval="1d",
                      auto_adjust=True, progress=False)
    if raw is None or raw.empty or "Close" not in raw:
        raise RuntimeError("Yahoo Finance returned no data.")
    close = raw["Close"].copy()
    close.index = pd.to_datetime(close.index).tz_localize(None)

    missing = [t for t in tickers if t not in close or close[t].dropna().empty]
    if missing:
        raise RuntimeError(f"No data downloaded for: {', '.join(missing)}")
    return close


# ===== Monthly returns and risk-free rate (Part 1) =====
def monthly_data(close):
    """Monthly simple returns of the sectors and SPY, the monthly T-bill rate and the EW benchmark."""
    # ASSUMPTION: prices_d is not defined in the reference code; we take the daily
    # closes of the 9 sector ETFs and SPY (the T-bill yield is handled separately below).
    prices_d = close[list(TICKERS) + [BENCHMARK]]

    prices_m = prices_d.resample("ME").last()          # last trading day of each month
    rets_all = prices_m.pct_change().iloc[1:]           # first month has no return

    rets = rets_all[list(TICKERS)]                     # 9 sector ETFs
    spy = rets_all[BENCHMARK].rename("spy")

    # T-bill yield at the previous month end, converted to a monthly rate
    rf_yield = close[RF_TICKER].ffill().resample("ME").last() / 100
    rf = (rf_yield / 12).shift(1).reindex(rets.index).rename("rf")

    # Equal-weight benchmark (Part 1): 1/9 in each sector every month
    ew_sectors = rets.mean(axis=1).rename("ew_sectors")
    return rets, spy, rf, ew_sectors


# ===== Strategy function (Part 1) =====
def momentum_signal(returns, lookback=LOOKBACK, skip=SKIP):
    """Momentum known at month end t: total return from month end t-lookback to month end t-skip."""
    # compound the last (lookback - skip) monthly returns, then skip the most recent month(s)
    return (1 + returns).rolling(lookback - skip).apply(np.prod, raw=True).shift(skip) - 1


def momentum_strategy(returns, n_top=N_TOP, lookback=LOOKBACK, skip=SKIP, cash_filter=False, rf=None):
    """Sector momentum backtest (gross of transaction costs).

    returns     : monthly returns of the sector ETFs
    n_top       : number of sectors held
    lookback    : formation period in months
    skip        : most recent months skipped
    cash_filter : if True, a selected sector with negative momentum is replaced by cash (needs rf)
    """
    # 1. Signal: past momentum of each sector, known at month end t
    signal = momentum_signal(returns, lookback, skip).dropna()

    # 2. Ranking and selection: the n_top sectors with the highest momentum
    rank = signal.rank(axis=1, ascending=False, method="first")
    selected = rank <= n_top
    if cash_filter:
        selected = selected & (signal > 0)          # optional: no sector with negative momentum

    # 3. Equal weights: 1/n_top for each selected sector, the rest (if any) in cash
    weights = selected.astype(float) / n_top
    weights["CASH"] = (n_top - selected.sum(axis=1)) / n_top

    # 4. Timing: weights decided at month end t are held during month t+1
    held = weights.shift(1).dropna()

    # 5. Strategy return = weighted sum of the returns in the holding month
    month_rets = returns.loc[held.index].copy()
    month_rets["CASH"] = 0.0 if rf is None else rf.loc[held.index]
    strategy = (held * month_rets).sum(axis=1).rename("strategy")
    holdings = held.apply(lambda row: ", ".join(row.index[row > 0]), axis=1).rename("holdings")
    return {"returns": strategy, "holdings": holdings, "weights": weights, "held": held}


# ===== Turnover and transaction costs (Part 4) =====
def turnover_costs(result, returns, rf=None, cost_bps=COST_BPS):
    """Turnover and transaction costs of a backtest result.

    result   : output of momentum_strategy() (uses "held", "returns" and, if present, "holdings")
    returns  : monthly returns of the sector ETFs
    rf       : monthly risk-free rate, only needed if the portfolio holds cash
    cost_bps : cost per trade in basis points of the traded value
    """
    held = result["held"]                                   # weights held during each month
    etfs = [c for c in held.columns if c != "CASH"]

    # 1. Returns of everything the portfolio can hold (cash earns the T-bill rate)
    r = returns.reindex(held.index)[etfs].copy()
    r["CASH"] = 0.0 if rf is None else rf.reindex(held.index)
    r = r[held.columns]

    # 2. Drifted weights at the end of each month, just before rebalancing
    drifted = held * (1 + r)
    drifted = drifted.div(drifted.sum(axis=1), axis=0)
    before = drifted.shift(1).fillna(0.0)                   # first month: start from cash

    # 3. Trades, turnover and costs (cash trades are free)
    trades = (held - before)[etfs]                          # + buy, - sell
    turnover = trades.abs().sum(axis=1).rename("turnover")
    cost = (turnover * cost_bps / 10_000).rename("cost")

    # 4. Net returns = gross minus turnover x COST_BPS / 10,000
    net = (result["returns"] - cost).rename("strategy_net")
    n_trades = (trades.abs() > 1e-9).sum(axis=1).rename("n_trades")
    out = pd.DataFrame({"turnover": turnover, "n_trades": n_trades, "cost": cost,
                        "strategy_gross": result["returns"], "strategy_net": net})
    if "holdings" in result:                                # sectors held per month
        out["holdings"] = result["holdings"].reindex(out.index)
    return out


# ===== Performance measures (Part 2) =====
# All measures are applied to LOG returns, np.log(1 + R).
def ann_return(r):
    return PERIODS * r.mean()

def ann_vol(r):
    return np.sqrt(PERIODS) * r.std()

def sharpe_ratio(r, rf):
    ex = r - rf                                             # excess return
    return (PERIODS * ex.mean()) / (np.sqrt(PERIODS) * ex.std())

def alpha_beta(r, b, rf):
    ex_r, ex_b = r - rf, b - rf
    beta = ex_r.cov(ex_b) / ex_b.var()                      # Lecture 3.3: cov / var
    alpha_m = ex_r.mean() - beta * ex_b.mean()              # monthly alpha
    eps = ex_r - alpha_m - beta * ex_b                      # idiosyncratic part
    return {'alpha': PERIODS * alpha_m,                     # annualized
            'beta': beta,                                   # NOT annualized
            'ir_regression': (PERIODS * alpha_m) / (np.sqrt(PERIODS) * eps.std(ddof=2))}

def information_ratio(r, b):
    te = r - b                                              # return difference vs benchmark
    ir = (PERIODS * te.mean()) / (np.sqrt(PERIODS) * te.std())
    return ir, np.sqrt(PERIODS) * te.std()                  # IR and annualized tracking error

def cumulative(r):
    return r.cumsum().apply(np.exp)                         # growth of 1 USD (Lecture 4)

def max_drawdown(r):
    P = cumulative(r)
    HWM = P.cummax().clip(lower=1.0)                        # high water mark, incl. the starting value of 1
    return ((HWM - P) / HWM).max()                          # Lecture 3.5 definition (positive number)


# ===== App helpers (new, not in the notebook) =====
def run_backtest(close, n_top=N_TOP, lookback=LOOKBACK, skip=SKIP, cost_bps=COST_BPS,
                 cash_filter=False, start_year=None):
    """Run the notebook steps in order and return monthly simple returns of all series.

    The backtest always runs on the full sample; `start_year` only cuts the finished
    series afterwards, so the signal history before the window is still used.
    """
    rets, spy, rf, ew_sectors = monthly_data(close)
    rf_cash = rf if cash_filter else None                   # as in the notebook: rf only needed for cash
    res = momentum_strategy(rets, n_top=n_top, lookback=lookback, skip=skip,
                            cash_filter=cash_filter, rf=rf_cash)
    tc = turnover_costs(res, rets, rf=rf_cash, cost_bps=cost_bps)

    # Equal-weight benchmark with the same cost rule: rebalanced to 1/9 every month, so the
    # drift away from 1/9 is traded back (first month: bought from cash, like the strategy)
    w_ew = pd.DataFrame(1 / len(TICKERS), index=tc.index, columns=list(TICKERS))
    tc_ew = turnover_costs({"held": w_ew, "returns": ew_sectors.reindex(tc.index)}, rets,
                           cost_bps=cost_bps)

    # simple monthly returns, all on the strategy's months (Feb 2000 onwards for 12-1)
    simple = pd.DataFrame({
        "Strategy (gross)": tc["strategy_gross"],
        "Strategy (net)": tc["strategy_net"],
        "SPY": spy,
        "Equal-weight (gross)": tc_ew["strategy_gross"],
        "Equal-weight (net)": tc_ew["strategy_net"],
    }).reindex(tc.index)
    extra = tc[["turnover", "cost", "holdings"]].copy()
    extra["ew_turnover"], extra["ew_cost"] = tc_ew["turnover"], tc_ew["cost"]
    rf_s = rf.reindex(tc.index)

    # latest decision: signal and weights at the last month end, held in the month after the sample
    latest = {"date": res["weights"].index[-1],
              "signal": momentum_signal(rets, lookback, skip).iloc[-1],
              "weights": res["weights"].iloc[-1]}

    if start_year is not None:
        keep = simple.index.year >= start_year
        simple, extra, rf_s = simple[keep], extra[keep], rf_s[keep]
    return {"simple": simple, "rf": rf_s, "extra": extra, "latest": latest}


def performance_table(bt):
    """Performance measures on log returns (columns = series, rows = measures)."""
    log_r = np.log(1 + bt["simple"])
    log_rf = np.log(1 + bt["rf"])
    spy = log_r["SPY"]

    table = {}
    for name in log_r.columns:
        r = log_r[name]
        col = {
            "Ann. average return": ann_return(r),
            "Ann. volatility": ann_vol(r),
            "Sharpe ratio": sharpe_ratio(r, log_rf),
            "Max drawdown": max_drawdown(r),
            "Alpha (ann., vs. SPY)": np.nan,
            "Beta (vs. SPY)": np.nan,
            "Information ratio (vs. SPY)": np.nan,
            "Annual turnover": np.nan,
            "Annual cost drag": np.nan,
        }
        if name != "SPY":
            ab = alpha_beta(r, spy, log_rf)
            col["Alpha (ann., vs. SPY)"] = ab["alpha"]
            col["Beta (vs. SPY)"] = ab["beta"]
            col["Information ratio (vs. SPY)"] = information_ratio(r, spy)[0]
        if name.startswith("Strategy"):
            col["Annual turnover"] = PERIODS * bt["extra"]["turnover"].mean()
            col["Annual cost drag"] = PERIODS * bt["extra"]["cost"].mean()
        elif name.startswith("Equal-weight"):
            col["Annual turnover"] = PERIODS * bt["extra"]["ew_turnover"].mean()
            col["Annual cost drag"] = PERIODS * bt["extra"]["ew_cost"].mean()
        table[name] = col
    return pd.DataFrame(table)


def wealth_index(simple_r):
    """Growth of 1 USD from log returns, with a starting value of 1 one month before the first return."""
    log_r = np.log(1 + simple_r)
    wealth = cumulative(log_r)
    start = log_r.index[0] - pd.offsets.MonthEnd(1)
    first = pd.DataFrame(1.0, index=[start], columns=wealth.columns) if isinstance(wealth, pd.DataFrame) \
        else pd.Series(1.0, index=[start], name=wealth.name)
    return pd.concat([first, wealth])


def drawdown_series(simple_r):
    """Drawdown path (negative numbers) with the same high-water-mark rule as max_drawdown."""
    P = wealth_index(simple_r)
    HWM = P.cummax().clip(lower=1.0)
    return -(HWM - P) / HWM
