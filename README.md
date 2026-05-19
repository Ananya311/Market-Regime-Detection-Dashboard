# Market Regime Detection Dashboard

An interactive Streamlit dashboard for detecting and comparing stock market regimes using unsupervised machine learning. It fetches price data from Yahoo Finance (or an uploaded CSV), engineers technical features, clusters the market into labeled regimes, and reports finance-focused risk metrics.

---

## Features

- Detects market regimes: Very Bearish, Bearish, Sideways, Bullish, Very Bullish
- Supports multiple clustering algorithms:
  - KMeans
  - DBSCAN
  - Gaussian Mixture Model
- Engineers technical features:
  - Daily return
  - Rolling volatility
  - RSI
  - Moving average crossover
  - 20-day momentum
- Price, volatility, return, and cumulative return charts colored by regime
- Regime transition heatmap
- Per-regime risk metrics: Sharpe Ratio, Sortino Ratio, annualized return/volatility, best/worst day
- Regime persistence analysis: average, median, and max duration
- Multi-ticker comparison of regimes and Sharpe Ratios
- CSV upload support with selectable date and price columns

---

## Project Structure

```text
market-regime-detection/
├── project.py          # Main Streamlit dashboard
├── requirements.txt    # Python package dependencies
├── README.md
└── .gitignore
```

---

## Installation

Navigate to the project folder:

```bash
cd path/to/market-regime-detection
```

Install the required packages:

```bash
pip install -r requirements.txt
```

If `pip` is not recognized, try:

```bash
python -m pip install -r requirements.txt
```

---

## Running the App

```bash
streamlit run project.py
```

If `streamlit` is not recognized, try:

```bash
python -m streamlit run project.py
```

The app will open in your browser at:

```
http://localhost:8501
```

---

## How to Use

1. Enter a ticker symbol (e.g. `AAPL`, `MSFT`, `NVDA`, `^GSPC`) in the sidebar.
2. Set a start and end date.
3. Select a clustering algorithm and configure its parameters.
4. Choose the features to use for clustering.
5. Explore the tabs:

| Tab | Description |
|---|---|
| **Market View** | Price, returns, volatility, and feature snapshot |
| **Transitions** | Regime-to-regime switch heatmap |
| **Risk Metrics** | Sharpe & Sortino ratios and other stats per regime |
| **Persistence** | How long each regime typically lasts |
| **Ticker Comparison** | Regime metrics compared across multiple tickers |

---

## CSV Upload

Upload a CSV instead of fetching from Yahoo Finance. After uploading, select:

- The **date column**
- The **price column**

Compatible with custom column names like `Tesla_Price`, `Apple_Price`, etc.

---

## Notes

- DBSCAN may label some data points as `Noise` when they don't fit any cluster.
- Sharpe and Sortino Ratios may be blank for regimes with too little data or zero volatility.
- Results vary based on the selected date range, features, and clustering algorithm.

---

## License

Built for learning and portfolio purposes — feel free to explore, fork, and experiment!
