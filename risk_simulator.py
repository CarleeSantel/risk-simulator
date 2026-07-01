import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from scipy.stats import norm
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

st.set_page_config(page_title="Portfolio Risk Simulator", layout="wide")
st.title("Real-Time Portfolio Risk Simulator")
st.caption("VaR · CVaR · Monte Carlo · Stress Testing · Stochastic Process Engine")

tab1, tab2 = st.tabs(["Risk Metrics", "Stochastic Process Engine"])

# ── SIDEBAR ────────────────────────────────────────────────────────────────────
st.sidebar.header("Portfolio")
default_tickers = "AAPL, MSFT, JPM, GS"
ticker_input = st.sidebar.text_input("Tickers (comma-separated)", default_tickers)
tickers = [t.strip().upper() for t in ticker_input.split(",") if t.strip()]

st.sidebar.markdown("**Weights** (must sum to 1.0)")
weights_input = {}
for t in tickers:
    weights_input[t] = st.sidebar.number_input(t, min_value=0.0, max_value=1.0,
                                                 value=round(1/len(tickers), 2),
                                                 step=0.01, key=t)
weight_sum = sum(weights_input.values())
if abs(weight_sum - 1.0) > 0.01:
    st.sidebar.error(f"Weights sum to {weight_sum:.2f} — must equal 1.0")
    st.stop()
weights = np.array([weights_input[t] for t in tickers])

confidence  = st.sidebar.slider("Confidence Level", 0.90, 0.99, 0.95, step=0.01)
period      = st.sidebar.selectbox("Historical Period", ["1y","2y","3y","5y"], index=1)
n_sims      = st.sidebar.select_slider("Monte Carlo Simulations",
                                        options=[1000,5000,10000,50000], value=10000)
port_value  = st.sidebar.number_input("Portfolio Value ($)", value=100_000, step=10_000)

# ── DATA ───────────────────────────────────────────────────────────────────────
with st.spinner("Fetching market data..."):
    raw    = yf.download(tickers, period=period, auto_adjust=True, progress=False)
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    if len(tickers) == 1:
        prices = prices.to_frame(name=tickers[0])
    prices  = prices.dropna()
    returns = prices.pct_change().dropna()

port_ret = returns.values @ weights
alpha    = 1 - confidence
mu       = port_ret.mean()
sigma    = port_ret.std()

hist_var  = np.percentile(port_ret, alpha*100)
param_var = norm.ppf(alpha, mu, sigma)
np.random.seed(42)
mc_var    = np.percentile(np.random.normal(mu, sigma, n_sims), alpha*100)
cvar      = port_ret[port_ret <= hist_var].mean()

def to_dollar(p): return p * port_value

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — RISK METRICS
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader(f"Risk Metrics at {confidence:.0%} Confidence")
    st.caption(f"Data as of {datetime.today().strftime('%b %d, %Y')}")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Historical VaR",   f"{hist_var:.2%}",  f"${to_dollar(hist_var):,.0f}")
    c2.metric("Parametric VaR",   f"{param_var:.2%}", f"${to_dollar(param_var):,.0f}")
    c3.metric("Monte Carlo VaR",  f"{mc_var:.2%}",    f"${to_dollar(mc_var):,.0f}")
    c4.metric("CVaR (Exp. Shortfall)", f"{cvar:.2%}", f"${to_dollar(cvar):,.0f}", delta_color="inverse")
    st.divider()

    col_l, col_r = st.columns([2,1])
    with col_l:
        st.subheader("Return Distribution")
        fig = px.histogram(x=port_ret, nbins=80, labels={"x":"Daily Return"},
                           color_discrete_sequence=["#4C78A8"], opacity=0.75)
        fig.add_vline(x=hist_var, line_color="red", line_width=2,
                      annotation_text=f"VaR {hist_var:.2%}", annotation_position="top left")
        fig.add_vline(x=cvar, line_color="darkred", line_width=2, line_dash="dash",
                      annotation_text=f"CVaR {cvar:.2%}", annotation_position="bottom left")
        fig.update_layout(showlegend=False, margin=dict(t=20,b=20))
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        st.subheader("Monte Carlo Paths (30d)")
        n_paths, days = 200, 30
        mc_paths = np.cumprod(1 + np.random.normal(mu, sigma, (days, n_paths)), axis=0) - 1
        fig2 = go.Figure()
        for i in range(n_paths):
            fig2.add_trace(go.Scatter(y=mc_paths[:,i], mode="lines",
                                       line=dict(width=0.5, color="rgba(76,120,168,0.15)"),
                                       showlegend=False))
        fig2.add_trace(go.Scatter(y=np.median(mc_paths,axis=1), mode="lines",
                                   line=dict(color="white", width=2), name="Median"))
        fig2.update_layout(yaxis_tickformat=".1%", xaxis_title="Days",
                            yaxis_title="Cumulative Return",
                            margin=dict(t=20,b=20), template="plotly_dark")
        st.plotly_chart(fig2, use_container_width=True)

    st.divider()
    st.subheader("Stress Test — Historical Crises")
    crisis_periods = {
        "2008 Financial Crisis": ("2008-09-01","2009-03-31"),
        "COVID Crash":           ("2020-02-19","2020-03-23"),
        "2022 Rate Shock":       ("2022-01-03","2022-10-14"),
        "2011 Debt Crisis":      ("2011-07-01","2011-10-03"),
    }
    rows = []
    for name,(s,e) in crisis_periods.items():
        cr = returns.loc[s:e]
        if len(cr)==0: continue
        pr   = cr.values @ weights
        tot  = (1+pr).prod()-1
        rows.append({"Crisis":name,"Total Loss":f"{tot:.2%}",
                     "Dollar Loss":f"${tot*port_value:,.0f}","Worst Day":f"{pr.min():.2%}",
                     "Trading Days":len(pr)})
    if rows:
        st.dataframe(pd.DataFrame(rows).set_index("Crisis"), use_container_width=True)

    st.divider()
    st.subheader("Per-Asset Risk")
    rows2 = []
    for i,t in enumerate(tickers):
        r = returns[t].values
        rows2.append({"Ticker":t,"Weight":f"{weights[i]:.0%}",
                      "Daily VaR (95%)":f"{np.percentile(r,5):.2%}",
                      "Ann. Vol":f"{r.std()*np.sqrt(252):.2%}"})
    st.dataframe(pd.DataFrame(rows2).set_index("Ticker"), use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — STOCHASTIC PROCESS ENGINE
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Stochastic Process Engine")
    st.caption("Simulate the generative model behind asset prices — not just measure historical risk")

    proc_col, param_col = st.columns([1,1])
    with proc_col:
        process = st.selectbox("Process", ["Geometric Brownian Motion (GBM)",
                                            "Merton Jump Diffusion"])
        ticker_single = st.selectbox("Calibrate to ticker", tickers)
        n_proc_paths  = st.slider("Paths", 50, 500, 200, step=50)
        horizon_days  = st.slider("Horizon (trading days)", 21, 252, 63)
        S0            = float(prices[ticker_single].iloc[-1])

    # Calibrate from data
    r_single = returns[ticker_single].values
    mu_cal   = r_single.mean() * 252
    sig_cal  = r_single.std()  * np.sqrt(252)

    with param_col:
        st.markdown("**Calibrated Parameters**")
        mu_use  = st.number_input("Annual Drift (μ)",  value=round(mu_cal,4),  step=0.01)
        sig_use = st.number_input("Annual Vol (σ)",    value=round(sig_cal,4), step=0.01)
        if process == "Merton Jump Diffusion":
            lam = st.number_input("Jump Intensity (λ/yr)", value=5.0,  step=1.0)
            mu_j= st.number_input("Mean Jump Size",        value=-0.05, step=0.01)
            sig_j=st.number_input("Jump Vol",              value=0.10,  step=0.01)

    dt = 1/252
    paths = np.zeros((horizon_days+1, n_proc_paths))
    paths[0] = S0

    if process == "Geometric Brownian Motion (GBM)":
        Z = np.random.standard_normal((horizon_days, n_proc_paths))
        for t in range(1, horizon_days+1):
            paths[t] = paths[t-1] * np.exp((mu_use - 0.5*sig_use**2)*dt
                                            + sig_use*np.sqrt(dt)*Z[t-1])
        label = "GBM"
        explanation = (
            "**GBM** assumes log-returns are normally distributed: "
            r"$dS = \mu S\,dt + \sigma S\,dW$. "
            "Drift μ pulls prices up; volatility σ adds Gaussian noise. "
            "The exponential form ensures prices stay positive."
        )

    else:  # Merton Jump Diffusion
        Z   = np.random.standard_normal((horizon_days, n_proc_paths))
        lam_dt = lam * dt
        for t in range(1, horizon_days+1):
            n_jumps = np.random.poisson(lam_dt, n_proc_paths)
            J       = np.exp(mu_j*n_jumps + sig_j*np.sqrt(n_jumps)*np.random.randn(n_proc_paths))
            drift_adj = mu_use - 0.5*sig_use**2 - lam*(np.exp(mu_j+0.5*sig_j**2)-1)
            paths[t] = paths[t-1] * np.exp(drift_adj*dt + sig_use*np.sqrt(dt)*Z[t-1]) * J
        label = "Merton Jump Diffusion"
        explanation = (
            "**Merton Jump Diffusion** augments GBM with a Poisson jump process: "
            r"$dS = \mu S\,dt + \sigma S\,dW + S(J-1)\,dN$. "
            "λ controls how often jumps occur; μⱼ and σⱼ control their size. "
            "This captures the fat tails and sudden drops that pure GBM misses — "
            "important for realistic risk measurement."
        )

    st.markdown(explanation)

    # Plot simulated paths
    fig3 = go.Figure()
    colors_path = [f"rgba(76,120,168,{0.15 if n_proc_paths > 100 else 0.3})"] * n_proc_paths
    for i in range(n_proc_paths):
        fig3.add_trace(go.Scatter(y=paths[:,i], mode="lines",
                                   line=dict(width=0.6, color=colors_path[i]),
                                   showlegend=False))
    fig3.add_trace(go.Scatter(y=np.median(paths,axis=1), mode="lines",
                               line=dict(color="white",width=2.5), name="Median"))
    fig3.add_trace(go.Scatter(y=np.percentile(paths,5,axis=1), mode="lines",
                               line=dict(color="red",width=1.5,dash="dash"), name="5th pct"))
    fig3.add_trace(go.Scatter(y=np.percentile(paths,95,axis=1), mode="lines",
                               line=dict(color="green",width=1.5,dash="dash"), name="95th pct"))
    fig3.update_layout(title=f"{label} — {ticker_single} — {horizon_days}-Day Forecast",
                        yaxis_title="Price ($)", xaxis_title="Trading Days",
                        template="plotly_dark", margin=dict(t=40,b=20))
    st.plotly_chart(fig3, use_container_width=True)

    # Terminal distribution
    terminal = paths[-1]
    fig4 = px.histogram(x=terminal, nbins=60, title="Terminal Price Distribution",
                         labels={"x":"Terminal Price ($)"},
                         color_discrete_sequence=["#F58518"], opacity=0.8)
    fig4.add_vline(x=S0, line_color="white", line_dash="dash",
                   annotation_text=f"Current: ${S0:.2f}")
    fig4.add_vline(x=np.percentile(terminal,5), line_color="red",
                   annotation_text=f"5th pct: ${np.percentile(terminal,5):.2f}")
    fig4.update_layout(margin=dict(t=40,b=20))
    st.plotly_chart(fig4, use_container_width=True)

    m1,m2,m3 = st.columns(3)
    m1.metric("Median Terminal Price", f"${np.median(terminal):.2f}")
    m2.metric("5th Percentile",        f"${np.percentile(terminal,5):.2f}",
              f"{(np.percentile(terminal,5)/S0-1):.1%}", delta_color="inverse")
    m3.metric("95th Percentile",       f"${np.percentile(terminal,95):.2f}",
              f"{(np.percentile(terminal,95)/S0-1):.1%}")

st.caption("Built with Python · yfinance · NumPy · SciPy · Streamlit · Plotly")
