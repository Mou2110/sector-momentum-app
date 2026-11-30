"""Streamlit app for our sector momentum strategy (Financial Modeling, Nova SBE).

Run locally:  streamlit run app.py
All calculations come from strategy.py, which contains the notebook functions unchanged.
"""
import altair as alt
import pandas as pd
import streamlit as st

import strategy as s

# Public GitHub repository of this app
REPO_URL = "https://github.com/Mou2110/sector-momentum-app"

st.set_page_config(page_title="Sector Momentum Strategy", page_icon="📈", layout="wide")

# Display names: sector names instead of tickers, SPY spelled out
SECTOR = {**s.TICKERS, "CASH": "Cash (T-bills)"}
LABEL = {"SPY": "S&P 500 (SPY)"}
COLORS = {"Strategy (net)": "#1f4e79", "S&P 500 (SPY)": "#c0504d", "Equal-weight (net)": "#9a9a9a"}
ACCENT, MUTED = "#1f4e79", "#c9d3df"

# less empty space above the title
st.markdown("<style>.block-container {padding-top: 2.5rem;}</style>", unsafe_allow_html=True)


# ----- Data (downloaded once, then cached so setting changes are instant) -----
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
DEFAULTS = {"lookback": s.LOOKBACK, "skip_last": True, "n_top": s.N_TOP, "cash_filter": False,
            "cost_bps": s.COST_BPS, "start_year": "Full sample"}
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


def reset_settings():
    for key, value in DEFAULTS.items():
        st.session_state[key] = value


with st.sidebar:
    st.header("Settings")

    st.subheader("Signal")
    lookback = st.slider("Lookback", 3, 12, key="lookback", format="%d months",
                         help="Momentum from month end t-lookback to month end t-1 "
                              "(or to month end t if the most recent month is not skipped).")
    skip_last = st.toggle("Skip most recent month", key="skip_last",
                          help="Classic 12-1 momentum leaves out the last month, because returns "
                               "tend to partly reverse over one month (short-term reversal). "
                               "Turn it off to use the full lookback up to month end t.")
    skip = s.SKIP if skip_last else 0

    st.subheader("Portfolio")
    n_top = st.slider("Sectors held", 1, 5, key="n_top", format="%d sectors",
                      help="The strongest sectors are bought with equal weights.")
    cash_filter = st.toggle("Cash filter", key="cash_filter",
                            help="A selected sector with negative momentum is replaced "
                                 "by cash earning the 3-month T-bill rate.")

    st.subheader("Costs")
    cost_bps = st.slider("Transaction cost per trade", 0, 100, key="cost_bps", format="%d bps",
                         help="Charged on turnover, in basis points of the traded value "
                              "(10 bps = 0.10%). Trades into and out of cash are free.")

# the first strategy month depends on the lookback, so the year list is built from the full run
full = s.run_backtest(close, n_top, lookback, skip, cost_bps, cash_filter)
years = sorted(set(full["simple"].index.year))
with st.sidebar:
    st.subheader("Evaluation window")
    if st.session_state["start_year"] not in ["Full sample"] + years[:-1]:
        st.session_state["start_year"] = "Full sample"
    start_year = st.selectbox("Start year", ["Full sample"] + years[:-1], key="start_year",
                              help="The backtest always uses the full history; "
                                   "the results are only cut to the chosen window afterwards.")
    st.divider()
    st.button("Reset to defaults", on_click=reset_settings, icon=":material/restart_alt:",
              width="stretch")

bt = full if start_year == "Full sample" else \
    s.run_backtest(close, n_top, lookback, skip, cost_bps, cash_filter, start_year=start_year)

simple = bt["simple"].rename(columns=LABEL)
table = s.performance_table(bt).rename(columns=LABEL)
first, last = simple.index[0], simple.index[-1]
signal_name = f"{lookback}-1 month" if skip else f"{lookback}-month"


# ----- 1. Header -----
st.title("📈 Sector Momentum Strategy")
st.markdown(
    f"Every month, buy the **{n_top} US sectors** with the strongest **{signal_name} return** "
    f"and hold them for one month. Backtest from **{first:%b %Y} to {last:%b %Y}** "
    f"({len(simple)} months), after **{cost_bps} bps** transaction costs"
    + (", with cash filter." if cash_filter else ".")
)

with st.expander("How does the strategy work?"):
    st.markdown(
        f"""
1. **Universe:** the 9 Select Sector SPDR ETFs, which together cover the S&P 500.
2. **Signal:** at each month end, the return of every sector over the past {lookback} months
   {"leaving out the most recent month (short-term returns tend to partly reverse)" if skip
    else "including the most recent month"}.
3. **Portfolio:** the {n_top} sectors with the highest signal are bought with equal weights and
   held during the following month. Only information available at the month end is used.
4. **Cash filter{" (on)" if cash_filter else " (off)"}:** a selected sector with negative momentum
   is replaced by cash earning the 3-month T-bill rate.
5. **Costs:** every trade costs {cost_bps} bps of the traded value. The equal-weight benchmark is
   rebalanced to 1/9 every month and pays the same costs; the S&P 500 is buy-and-hold.
"""
    )


# ----- 2. Key figures: strategy (net) vs. S&P 500 -----
net, spy = table["Strategy (net)"], table["S&P 500 (SPY)"]


def pp(a, b):
    return f"{(a - b) * 100:+.2f} pp vs. S&P 500"


c1, c2, c3, c4 = st.columns(4)
c1.metric("Annual return", f"{net['Ann. average return']:.2%}",
          pp(net["Ann. average return"], spy["Ann. average return"]), border=True,
          help=f"Average log return per year after costs. S&P 500: {spy['Ann. average return']:.2%}")
c2.metric("Sharpe ratio", f"{net['Sharpe ratio']:.2f}",
          f"{net['Sharpe ratio'] - spy['Sharpe ratio']:+.2f} vs. S&P 500", border=True,
          help=f"Excess return over T-bills per unit of risk. S&P 500: {spy['Sharpe ratio']:.2f}")
c3.metric("Volatility", f"{net['Ann. volatility']:.2%}",
          pp(net["Ann. volatility"], spy["Ann. volatility"]), delta_color="inverse", border=True,
          help=f"Annualized standard deviation of monthly returns. S&P 500: {spy['Ann. volatility']:.2%}")
c4.metric("Max drawdown", f"{net['Max drawdown']:.2%}",
          pp(net["Max drawdown"], spy["Max drawdown"]), delta_color="inverse", border=True,
          help=f"Largest fall from a previous peak. S&P 500: {spy['Max drawdown']:.2%}")
st.caption("Strategy after transaction costs, compared with the S&P 500 (SPY).")


# ----- 3. Current portfolio and momentum ranking -----
latest = bt["latest"]
next_month = latest["date"] + pd.offsets.MonthEnd(1)
held_now = latest["weights"][latest["weights"] > 0]

with st.container(border=True):
    left, right = st.columns([1, 2], gap="large")
    with left:
        st.subheader(f"Portfolio for {next_month:%B %Y}")
        st.caption(f"Based on prices up to {latest['date']:%d %b %Y}")
        for ticker, weight in held_now.items():
            st.markdown(f"**{SECTOR[ticker]}**  \n"
                        f":gray[{ticker if ticker != 'CASH' else '3-month T-bill'} · {weight:.0%}]")
    with right:
        mom = latest["signal"].rename("Momentum").to_frame()
        mom["Sector"] = [SECTOR[t] for t in mom.index]
        mom["Held"] = [t in held_now.index for t in mom.index]
        bars = alt.Chart(mom).encode(
            x=alt.X("Momentum:Q", title=f"{signal_name} return", axis=alt.Axis(format="%")),
            y=alt.Y("Sector:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False, labelLimit=200)),
            tooltip=[alt.Tooltip("Sector:N"), alt.Tooltip("Momentum:Q", format=".1%")],
        )
        chart = (
            bars.mark_bar(cornerRadiusEnd=3).encode(
                color=alt.condition("datum.Held", alt.value(ACCENT), alt.value(MUTED)))
            + bars.mark_text(align="left", dx=4, color="#555").encode(text=alt.Text("Momentum:Q", format=".1%"))
        ).properties(height=300, title="Momentum ranking of all 9 sectors (dark = held)")
        st.altair_chart(chart, width="stretch")


# ----- 4. Charts and tables in tabs -----
def line_chart(df, y_title, fmt, axis_fmt=None, log=False, area=False):
    """Interactive line chart: a hover rule shows all series for the month under the mouse,
    and clicking a legend entry highlights that series."""
    data = df.rename_axis("Date").reset_index().melt("Date", var_name="Series", value_name="Value")
    color = alt.Color("Series:N", scale=alt.Scale(domain=list(df.columns),
                                                  range=[COLORS[c] for c in df.columns]),
                      legend=alt.Legend(orient="top", title=None, symbolOpacity=1))
    if log:   # fit the log axis to the data instead of whole powers of ten
        scale = alt.Scale(type="log", nice=False,
                          domain=[df.min().min() * 0.92, df.max().max() * 1.08])
    else:
        scale = alt.Scale()
    y = alt.Y("Value:Q", title=y_title, axis=alt.Axis(format=axis_fmt or fmt), scale=scale)
    hover = alt.selection_point(fields=["Date"], nearest=True, on="pointerover", empty=False)
    focus = alt.selection_point(fields=["Series"], bind="legend")
    base = alt.Chart(data).encode(x=alt.X("Date:T", title=None))

    layers = []
    if area:
        y_area = alt.Y("Value:Q", stack=None)              # overlapping areas, not stacked
        layers.append(base.mark_area(opacity=0.12).encode(y=y_area, color=color))
    lines = base.mark_line(strokeWidth=2).encode(
        y=y, color=color, opacity=alt.condition(focus, alt.value(1), alt.value(0.15))).add_params(focus)
    points = base.mark_point(filled=True, size=45).encode(
        y=y, color=color, opacity=alt.condition(hover, alt.value(1), alt.value(0)))
    rule = base.transform_pivot("Series", value="Value", groupby=["Date"]).mark_rule(color="#888").encode(
        opacity=alt.condition(hover, alt.value(0.5), alt.value(0)),
        tooltip=[alt.Tooltip("Date:T", format="%b %Y", title="Month")]
                + [alt.Tooltip(field=c, type="quantitative", format=fmt, title=c) for c in df.columns],
    ).add_params(hover)
    return alt.layer(*layers, lines, points, rule).properties(height=400)


series = list(COLORS)
tab_perf, tab_dd, tab_table, tab_hold = st.tabs(
    ["Cumulative performance", "Drawdowns", "Performance table", "Holdings history"])

with tab_perf:
    st.altair_chart(line_chart(s.wealth_index(simple[series]), "Growth of 1 USD (log scale)",
                               ",.2f", axis_fmt="~g", log=True), width="stretch")
    st.caption("Hover over the chart to compare values; click a legend entry to focus on one series. "
               "Log scale: equal vertical distances mean equal percentage changes.")

with tab_dd:
    st.altair_chart(line_chart(s.drawdown_series(simple[["Strategy (net)", "S&P 500 (SPY)"]]),
                               "Drawdown from previous peak", ".0%", area=True),
                    width="stretch")

with tab_table:
    show_gross = st.toggle("Show returns before costs (gross)", value=False)
    cols = [c for c in table.columns if show_gross or "(gross)" not in c]
    PCT_ROWS = ["Ann. average return", "Ann. volatility", "Max drawdown",
                "Alpha (ann., vs. SPY)", "Annual turnover", "Annual cost drag"]

    def fmt_cell(row, x):
        if pd.isna(x):
            return "–"
        return f"{x:.2%}" if row in PCT_ROWS else f"{x:.2f}"

    shown = pd.DataFrame({c: [fmt_cell(r, table.loc[r, c]) for r in table.index] for c in cols},
                         index=table.index)
    st.dataframe(shown, width="stretch", height=(len(shown) + 1) * 35 + 3)
    st.caption("All measures are calculated on monthly log returns, ln(1 + R). Means x 12, volatility "
               "x sqrt(12), alpha x 12, beta not annualized. Sharpe ratio uses the 3-month T-bill rate. "
               "Information ratio = 12 x mean(r - SPY) / (sqrt(12) x std(r - SPY)). "
               "The equal-weight portfolio is rebalanced to 1/9 each month; its net returns carry the same "
               "transaction costs as the strategy. SPY is buy-and-hold, so no costs are charged.")

with tab_hold:
    hold = bt["extra"][["holdings", "turnover"]].tail(12).iloc[::-1]
    hold = pd.DataFrame({
        "Month": hold.index.strftime("%b %Y"),
        "Sectors held": [", ".join(SECTOR[t] for t in h.split(", ")) for h in hold["holdings"]],
        "Turnover": hold["turnover"],
    })
    st.dataframe(hold, hide_index=True, width="stretch",
                 column_config={"Turnover": st.column_config.ProgressColumn(
                     "Turnover", help="Share of the portfolio traded at the start of the month",
                     format="percent", min_value=0.0, max_value=2.0)})


# ----- 5. Footnote -----
st.divider()
st.caption(
    f"Data: Yahoo Finance via yfinance (daily adjusted closes, month-end prices; risk-free rate: ^IRX "
    f"13-week T-bill yield). Price sample {s.START_DATE} to {s.END_DATE}. "
    f"Past performance is not indicative of future results. "
    f"Source code: [GitHub]({REPO_URL})."
)
