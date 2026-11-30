"""Streamlit app for our sector momentum strategy (Financial Modeling, Nova SBE).

Run locally:  streamlit run app.py
All calculations come from strategy.py, which contains the notebook functions unchanged.
"""
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import streamlit as st

import strategy as s

# Public GitHub repository of this app
REPO_URL = "https://github.com/Mou2110/sector-momentum-app"

st.set_page_config(page_title="Sector Momentum Strategy", layout="wide")


# ----- Data (downloaded once, then cached so slider changes are instant) -----
@st.cache_data(show_spinner="Downloading prices from Yahoo Finance ...", ttl=24 * 3600)
def get_prices():
    return s.load_prices(s.START_DATE, s.END_DATE)


try:
    close = get_prices()
except Exception as err:  # network problems, Yahoo rate limits, missing tickers
    st.error(
        "Could not download the price data from Yahoo Finance. "
        "Please reload the page in a minute.\n\n"
        f"Details: {err}"
    )
    st.stop()


# ----- Sidebar: assumptions the user can change -----
st.sidebar.header("Strategy settings")
n_top = st.sidebar.slider("Number of sectors held", 1, 5, s.N_TOP)
lookback = st.sidebar.slider("Lookback (months)", 3, 12, s.LOOKBACK,
                             help="Momentum from month end t-lookback to month end t-1 "
                                  "(or to month end t if the most recent month is not skipped).")
skip_last = st.sidebar.toggle("Skip most recent month", value=True,
                              help="Classic 12-1 momentum leaves out the last month, because returns "
                                   "tend to partly reverse over one month (short-term reversal). "
                                   "Turn it off to use the full lookback up to month end t.")
skip = s.SKIP if skip_last else 0
cost_bps = st.sidebar.slider("Transaction cost per trade (bps)", 0, 100, s.COST_BPS)
cash_filter = st.sidebar.toggle("Cash filter", value=False,
                                help="A selected sector with negative momentum is replaced "
                                     "by cash earning the 3-month T-bill rate.")

# the first strategy month depends on the lookback, so the year list is built from a dry run
full = s.run_backtest(close, n_top, lookback, skip, cost_bps, cash_filter)
years = sorted(set(full["simple"].index.year))
start_year = st.sidebar.selectbox("Start of evaluation window", ["Full sample"] + years[:-1],
                                  help="The backtest always uses the full history; "
                                       "the results are only cut to the chosen window afterwards.")
if start_year == "Full sample":
    bt = full
else:
    bt = s.run_backtest(close, n_top, lookback, skip, cost_bps, cash_filter, start_year=start_year)

simple = bt["simple"]
table = s.performance_table(bt)
first, last = simple.index[0], simple.index[-1]


# ----- 1. Title and short description -----
st.title("Sector Momentum Strategy")
st.markdown(
    f"Each month we rank the 9 US sector ETFs by their past "
    + (f"{lookback}-1 month return (most recent month skipped)" if skip
       else f"{lookback}-month return (most recent month included)")
    + f" and hold the "
    f"top {n_top} with equal weights in the following month. Transaction costs of {cost_bps} bps "
    f"are charged on turnover"
    + (", and selected sectors with negative momentum are replaced by T-bills (cash filter on). "
       if cash_filter else ". ")
    + "Change the settings in the sidebar and all results update live."
)
st.caption(f"Evaluation window: {first:%b %Y} to {last:%b %Y} ({len(simple)} months)")


# ----- 2. Key figures: strategy (net) vs. SPY -----
net, spy = table["Strategy (net)"], table["SPY"]
c1, c2, c3 = st.columns(3)
c1.metric("Ann. return (net)", f"{net['Ann. average return']:.2%}",
          f"{(net['Ann. average return'] - spy['Ann. average return'])*100:+.2f} pp vs. SPY ({spy['Ann. average return']:.2%})")
c2.metric("Sharpe ratio (net)", f"{net['Sharpe ratio']:.2f}",
          f"{net['Sharpe ratio'] - spy['Sharpe ratio']:+.2f} vs. SPY ({spy['Sharpe ratio']:.2f})")
c3.metric("Max drawdown (net)", f"{net['Max drawdown']:.2%}",
          f"{(net['Max drawdown'] - spy['Max drawdown'])*100:+.2f} pp vs. SPY ({spy['Max drawdown']:.2%})",
          delta_color="inverse")


# ----- 3. Performance table -----
st.subheader("Performance")
PCT_ROWS = ["Ann. average return", "Ann. volatility", "Max drawdown",
            "Alpha (ann., vs. SPY)", "Annual turnover", "Annual cost drag"]


def fmt_cell(row, x):
    if pd.isna(x):
        return ""
    return f"{x:.2%}" if row in PCT_ROWS else f"{x:.2f}"


shown = pd.DataFrame({c: [fmt_cell(r, table.loc[r, c]) for r in table.index] for c in table.columns},
                     index=table.index)
st.table(shown)
st.caption("All measures are calculated on monthly log returns, ln(1 + R). Means x 12, volatility x sqrt(12), "
           "alpha x 12, beta not annualized. Sharpe ratio uses the 3-month T-bill rate. "
           "Information ratio = 12 x mean(r - SPY) / (sqrt(12) x std(r - SPY)). "
           "The equal-weight portfolio is rebalanced to 1/9 each month; its net returns carry the same "
           "transaction costs as the strategy. SPY is buy-and-hold, so no costs are charged.")


# ----- 4. Cumulative performance and 5. drawdowns -----
COLORS = {"Strategy (net)": "#1f4e79", "SPY": "#c0504d", "Equal-weight (net)": "#7f7f7f"}
series = list(COLORS)

wealth = s.wealth_index(simple[series])
fig, ax = plt.subplots(figsize=(10, 4.5))
for name in series:
    ax.plot(wealth.index, wealth[name], label=name, color=COLORS[name], lw=1.6)
ax.set_yscale("log")
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda y, _: f"{y:g}"))
ax.set_ylabel("Growth of 1 USD (log scale)")
ax.grid(alpha=0.3, which="both")
ax.legend(frameon=False)
ax.set_title("Cumulative performance")
st.pyplot(fig)
plt.close(fig)

dd = s.drawdown_series(simple[["Strategy (net)", "SPY"]])
fig, ax = plt.subplots(figsize=(10, 3.5))
for name in dd.columns:
    ax.plot(dd.index, dd[name], label=name, color=COLORS[name], lw=1.4)
    ax.fill_between(dd.index, dd[name], 0, color=COLORS[name], alpha=0.12)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.set_ylabel("Drawdown")
ax.grid(alpha=0.3)
ax.legend(frameon=False, loc="lower right")
ax.set_title("Drawdown")
st.pyplot(fig)
plt.close(fig)

with st.expander("Holdings in the last 12 months"):
    st.dataframe(bt["extra"]["holdings"].tail(12).rename(lambda d: d.strftime("%b %Y")).to_frame("Sectors held"))


# ----- 6. Footnote -----
st.divider()
st.caption(
    f"Data: Yahoo Finance via yfinance (daily adjusted closes, month-end prices; risk-free rate: ^IRX "
    f"13-week T-bill yield). Price sample {s.START_DATE} to {s.END_DATE}. "
    f"Past performance is not indicative of future results. "
    f"Source code: [GitHub]({REPO_URL})."
)
