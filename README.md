# Risk Simulator
## Multi-model VaR, CVaR, and stochastic price path simulation — all in one Streamlit app

This tool lets you measure the downside risk of any stock portfolio using three methods — historical simulation, parametric (normal distribution), and Monte Carlo — and then simulate future price paths using either Geometric Brownian Motion or Merton Jump Diffusion. Parameters are calibrated from real market data pulled live via yfinance. The goal was to build one place where you can stress-test a portfolio across a range of risk models and see how sensitive your estimates are to your assumptions.

---

## Installation (run it yourself)

Requires Python 3.9+.

```bash
git clone https://github.com/CarleeSantel/risk-simulator.git
cd risk-simulator
pip install streamlit yfinance pandas numpy scipy plotly
streamlit run risk_simulator.py
```

The app opens in your browser automatically.

---

## Installation (contribute)

```bash
git clone https://github.com/CarleeSantel/risk-simulator.git
cd risk-simulator
pip install streamlit yfinance pandas numpy scipy plotly
```

Make changes to `risk_simulator.py`, then run `streamlit run risk_simulator.py` to see them live. Streamlit hot-reloads on save.

---

## Contributing

Open an issue before submitting a pull request so we can discuss the change first. Keep PRs focused — one feature or fix per PR.

---

## Known issues

- Monte Carlo runtime slows noticeably above ~10,000 simulations
- Merton jump parameters (intensity, jump mean/size) are hardcoded defaults — a future version should let users calibrate these from historical data
- No support for multi-asset correlation structure in the stochastic process engine yet
