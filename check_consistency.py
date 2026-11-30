"""Consistency check: the app's backtest with default settings vs. the notebook numbers.

Run:  python check_consistency.py
Small differences in the last digit are rounding; larger ones can come from Yahoo data revisions.
"""
import numpy as np
from strategy import load_prices, run_backtest, performance_table

# Notebook results (top 3, 12-1, 10 bps, no cash filter, Feb 2000 to Oct 2026)
EXPECTED = {
    "Ann. average return":         [0.0947, 0.0893, 0.0807, 0.0879],
    "Ann. volatility":             [0.1509, 0.1510, 0.1517, 0.1478],
    "Sharpe ratio":                [0.50, 0.46, 0.40, 0.46],
    "Max drawdown":                [0.4121, 0.4143, 0.5078, 0.4912],
    "Alpha (ann., vs. SPY)":       [0.0231, 0.0177, np.nan, 0.0114],
    "Beta (vs. SPY)":              [0.85, 0.85, np.nan, 0.93],
    "Information ratio (vs. SPY)": [0.17, 0.11, np.nan, 0.16],
    "Annual turnover":             [5.35, 5.35, np.nan, np.nan],   # "about 535%"
    "Annual cost drag":            [0.0054, 0.0054, np.nan, np.nan],  # "about 0.54%"
}
COLS = ["Strategy (gross)", "Strategy (net)", "SPY", "Equal-weight (gross)"]
PCT_ROWS = {"Ann. average return", "Ann. volatility", "Max drawdown",
            "Alpha (ann., vs. SPY)", "Annual turnover", "Annual cost drag"}
# allowed absolute difference: 0.05 percentage points or 0.01 for ratios (rounding);
# turnover and cost drag were given as "about", so they get a looser band
TOL = {"Annual turnover": 0.05, "Annual cost drag": 0.0002}


def fmt(row, x):
    if np.isnan(x):
        return ""
    return f"{x:.2%}" if row in PCT_ROWS else f"{x:.2f}"


def main():
    close = load_prices()
    bt = run_backtest(close)                # all defaults
    idx = bt["simple"].index
    print(f"Strategy months: {idx[0]:%b %Y} to {idx[-1]:%b %Y} ({len(idx)} months, expected 321)\n")

    table = performance_table(bt)
    cols = COLS                            # notebook columns (EW benchmark is gross there)
    n_fail = 0
    print(f"{'':30s}" + "".join(f"{c:>26s}" for c in cols))
    for row, exp in EXPECTED.items():
        line = f"{row:30s}"
        for col, e in zip(cols, exp):
            got = table.loc[row, col]
            if np.isnan(e):
                line += f"{'':>26s}"
                continue
            tol = TOL.get(row, 0.0006 if row in PCT_ROWS else 0.011)
            ok = abs(got - e) <= tol
            n_fail += not ok
            line += f"{fmt(row, got) + ' vs ' + fmt(row, e) + (' ok' if ok else ' !!'):>26s}"
        print(line)

    print()
    print("Format: app value vs notebook value.")
    print("All values match." if n_fail == 0 else f"{n_fail} value(s) outside tolerance (marked !!).")
    if len(idx) != 321:
        print("Warning: number of strategy months differs from 321.")


if __name__ == "__main__":
    main()
