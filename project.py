from datetime import date
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf
from sklearn.cluster import DBSCAN, KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


TRADING_DAYS = 252
LABEL_ORDER = ["Very Bearish", "Bearish", "Sideways", "Bullish", "Very Bullish"]
PALETTE = {
    "Very Bearish": "#b2182b",
    "Bearish": "#ef8a62",
    "Sideways": "#fddbc7",
    "Bullish": "#67a9cf",
    "Very Bullish": "#2166ac",
    "Noise": "#7f7f7f",
}


st.set_page_config(page_title="Market Regime Detection", layout="wide")
st.title("Market Regime Detection Dashboard")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [
            "_".join(str(part) for part in col if str(part) != "").strip("_")
            for col in df.columns.values
        ]
    df.columns = [str(col).strip().replace(" ", "").replace("_", "") for col in df.columns]
    return df


def find_column(df: pd.DataFrame, names: Union[str, List[str]]) -> Optional[str]:
    search_names = [names] if isinstance(names, str) else names
    matches = [
        col
        for col in df.columns
        if any(name.lower() in col.lower() for name in search_names)
    ]
    return matches[0] if matches else None


@st.cache_data(show_spinner=False)
def download_data(ticker_symbol: str, start: date, end: date) -> pd.DataFrame:
    data = yf.download(ticker_symbol, start=start, end=end, progress=False, auto_adjust=False)
    data.reset_index(inplace=True)
    return data


def load_price_data(
    ticker_symbol: str,
    start: date,
    end: date,
    uploaded_df: Optional[pd.DataFrame] = None,
    date_column: Optional[str] = None,
    price_column: Optional[str] = None,
) -> pd.DataFrame:
    if uploaded_df is not None:
        df = uploaded_df.copy()
    else:
        df = download_data(ticker_symbol, start, end)

    df = normalize_columns(df)
    date_col = date_column or find_column(df, "Date")
    close_col = price_column or find_column(df, ["Close", "Price", "AdjClose"])

    if date_col is None:
        raise ValueError("Couldn't find a Date column in the data.")
    if close_col is None:
        raise ValueError("Couldn't find a Close column in the data. Please check ticker or file.")

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[close_col] = pd.to_numeric(df[close_col], errors="coerce")
    df = df.rename(columns={date_col: "Date", close_col: "Close"})
    df = df.dropna(subset=["Date", "Close"]).sort_values("Date").reset_index(drop=True)
    if df.empty:
        raise ValueError("No usable price rows found. Check the ticker, CSV, or date range.")
    return df


def add_technical_features(df: pd.DataFrame, volatility_window: int, rsi_window: int) -> pd.DataFrame:
    df = df.copy()
    df["Return"] = df["Close"].pct_change()
    df["Volatility"] = df["Return"].rolling(window=volatility_window).std()

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(window=rsi_window).mean()
    loss = -delta.clip(upper=0).rolling(window=rsi_window).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))
    df["RSI"] = df["RSI"].fillna(50)

    df["ShortMA"] = df["Close"].rolling(window=20).mean()
    df["LongMA"] = df["Close"].rolling(window=50).mean()
    df["MACrossover"] = (df["ShortMA"] / df["LongMA"]) - 1
    df["Momentum20D"] = df["Close"].pct_change(20)
    return df


def cluster_features(
    features: pd.DataFrame,
    algorithm: str,
    num_regimes: int,
    dbscan_eps: float,
    dbscan_min_samples: int,
) -> np.ndarray:
    scaled_features = StandardScaler().fit_transform(features)

    if algorithm == "KMeans":
        model = KMeans(n_clusters=num_regimes, random_state=42, n_init=10)
        return model.fit_predict(scaled_features)

    if algorithm == "Gaussian Mixture Model":
        model = GaussianMixture(n_components=num_regimes, random_state=42, covariance_type="full")
        return model.fit_predict(scaled_features)

    model = DBSCAN(eps=dbscan_eps, min_samples=dbscan_min_samples)
    return model.fit_predict(scaled_features)


def label_regimes(df: pd.DataFrame) -> Dict[int, str]:
    valid = df.dropna(subset=["Regime"])
    regime_returns = valid[valid["Regime"] != -1].groupby("Regime")["Return"].mean().sort_values()
    labels: Dict[int, str] = {}

    if len(regime_returns) == 0:
        return {-1: "Noise"}

    if len(regime_returns) == 1:
        labels[int(regime_returns.index[0])] = "Sideways"
    elif len(regime_returns) == 2:
        labels[int(regime_returns.index[0])] = "Bearish"
        labels[int(regime_returns.index[1])] = "Bullish"
    elif len(regime_returns) == 3:
        for regime, label in zip(regime_returns.index, ["Bearish", "Sideways", "Bullish"]):
            labels[int(regime)] = label
    else:
        selected_labels = LABEL_ORDER[-len(regime_returns) :]
        if len(regime_returns) == 4:
            selected_labels = ["Very Bearish", "Bearish", "Bullish", "Very Bullish"]
        for regime, label in zip(regime_returns.index, selected_labels):
            labels[int(regime)] = label

    if (valid["Regime"] == -1).any():
        labels[-1] = "Noise"
    return labels


def detect_regimes(
    df: pd.DataFrame,
    algorithm: str,
    num_regimes: int,
    volatility_window: int,
    rsi_window: int,
    selected_features: List[str],
    dbscan_eps: float,
    dbscan_min_samples: int,
) -> Tuple[pd.DataFrame, Dict[int, str]]:
    df = add_technical_features(df, volatility_window, rsi_window)
    features = df[selected_features].replace([np.inf, -np.inf], np.nan).dropna()

    if len(features) < max(num_regimes, dbscan_min_samples, 5):
        raise ValueError("Not enough valid rows after feature engineering. Try a longer date range.")

    df["Regime"] = np.nan
    df.loc[features.index, "Regime"] = cluster_features(
        features,
        algorithm,
        num_regimes,
        dbscan_eps,
        dbscan_min_samples,
    )
    df["Regime"] = df["Regime"].astype("Int64")

    labels = label_regimes(df)
    df["RegimeLabel"] = df["Regime"].map(labels)
    df["CumulativeReturn"] = (1 + df["Return"].fillna(0)).cumprod() - 1
    return df, labels


def regime_colors(labels: pd.Series) -> Dict[str, str]:
    return {label: PALETTE.get(label, "#999999") for label in labels.dropna().unique()}


def transition_matrix(df: pd.DataFrame) -> pd.DataFrame:
    transitions = df["RegimeLabel"].dropna().to_frame()
    transitions["NextRegime"] = transitions["RegimeLabel"].shift(-1)
    transitions = transitions.dropna()
    transitions = transitions[transitions["RegimeLabel"] != transitions["NextRegime"]]

    matrix = pd.crosstab(transitions["RegimeLabel"], transitions["NextRegime"])
    ordered = [label for label in LABEL_ORDER + ["Noise"] if label in set(matrix.index) | set(matrix.columns)]
    matrix = matrix.reindex(index=ordered, columns=ordered, fill_value=0)
    return matrix


def persistence_table(df: pd.DataFrame) -> pd.DataFrame:
    valid = df.dropna(subset=["RegimeLabel"]).copy()
    valid["RunId"] = (valid["RegimeLabel"] != valid["RegimeLabel"].shift()).cumsum()
    runs = valid.groupby(["RunId", "RegimeLabel"]).agg(
        Start=("Date", "min"),
        End=("Date", "max"),
        Days=("Date", "count"),
    )
    summary = runs.reset_index().groupby("RegimeLabel")["Days"].agg(
        Occurrences="count",
        AverageDays="mean",
        MedianDays="median",
        MaxDays="max",
    )
    return summary.round(2)


def risk_metrics(df: pd.DataFrame, risk_free_rate: float) -> pd.DataFrame:
    daily_rf = risk_free_rate / TRADING_DAYS

    def downside_std(series: pd.Series) -> float:
        downside = series[series < daily_rf] - daily_rf
        return downside.std()

    grouped = df.dropna(subset=["RegimeLabel", "Return"]).groupby("RegimeLabel")["Return"]
    summary = grouped.agg(
        Observations="count",
        AvgDailyReturn="mean",
        DailyVolatility="std",
        BestDay="max",
        WorstDay="min",
    )
    summary["AnnualizedReturn"] = (1 + summary["AvgDailyReturn"]) ** TRADING_DAYS - 1
    summary["AnnualizedVolatility"] = summary["DailyVolatility"] * np.sqrt(TRADING_DAYS)
    summary["SharpeRatio"] = (
        (summary["AvgDailyReturn"] - daily_rf) / summary["DailyVolatility"]
    ) * np.sqrt(TRADING_DAYS)
    summary["SortinoRatio"] = (
        (summary["AvgDailyReturn"] - daily_rf) / grouped.apply(downside_std)
    ) * np.sqrt(TRADING_DAYS)
    return summary.replace([np.inf, -np.inf], np.nan).round(4)


def compare_tickers(
    tickers: List[str],
    start: date,
    end: date,
    algorithm: str,
    num_regimes: int,
    volatility_window: int,
    rsi_window: int,
    selected_features: List[str],
    dbscan_eps: float,
    dbscan_min_samples: int,
    annual_risk_free_rate: float,
) -> pd.DataFrame:
    rows = []
    for ticker_symbol in tickers:
        try:
            ticker_df = load_price_data(ticker_symbol, start, end)
            ticker_df, _ = detect_regimes(
                ticker_df,
                algorithm,
                num_regimes,
                volatility_window,
                rsi_window,
                selected_features,
                dbscan_eps,
                dbscan_min_samples,
            )
            latest = ticker_df.dropna(subset=["RegimeLabel"]).iloc[-1]
            metrics = risk_metrics(ticker_df, annual_risk_free_rate)
            for regime, row in metrics.iterrows():
                rows.append(
                    {
                        "Ticker": ticker_symbol,
                        "Regime": regime,
                        "Days": int(row["Observations"]),
                        "SharpeRatio": row["SharpeRatio"],
                        "AnnualizedReturn": row["AnnualizedReturn"],
                        "AnnualizedVolatility": row["AnnualizedVolatility"],
                        "LatestRegime": latest["RegimeLabel"],
                    }
                )
        except Exception as exc:
            rows.append({"Ticker": ticker_symbol, "Regime": "Error", "LatestRegime": str(exc)})
    return pd.DataFrame(rows)


st.sidebar.header("Settings")
ticker = st.sidebar.text_input("Ticker", "AAPL", help="Example: AAPL, MSFT, ^GSPC")
comparison_tickers = st.sidebar.text_input(
    "Compare tickers",
    "MSFT, NVDA, ^GSPC",
    help="Comma-separated tickers for cross-stock regime comparison.",
)

start_date = st.sidebar.date_input("Start Date", pd.to_datetime("2018-01-01"))
end_date = st.sidebar.date_input("End Date", date.today())

algorithm = st.sidebar.selectbox(
    "Clustering algorithm",
    ["KMeans", "DBSCAN", "Gaussian Mixture Model"],
)
num_regimes = st.sidebar.slider(
    "Number of Regimes",
    2,
    5,
    3,
    disabled=algorithm == "DBSCAN",
)
rolling_window = st.sidebar.slider("Volatility Window (days)", 5, 50, 10)
rsi_window = st.sidebar.slider("RSI Window (days)", 7, 30, 14)
risk_free_rate = st.sidebar.number_input(
    "Annual risk-free rate",
    min_value=0.0,
    max_value=0.25,
    value=0.04,
    step=0.005,
    format="%.3f",
)

feature_options = ["Return", "Volatility", "RSI", "MACrossover", "Momentum20D"]
selected_features = st.sidebar.multiselect(
    "Features used for clustering",
    feature_options,
    default=["Return", "Volatility", "RSI", "MACrossover"],
)

if algorithm == "DBSCAN":
    dbscan_eps = st.sidebar.slider("DBSCAN eps", 0.1, 3.0, 0.8, 0.1)
    dbscan_min_samples = st.sidebar.slider("DBSCAN min samples", 3, 30, 8)
else:
    dbscan_eps = 0.8
    dbscan_min_samples = 8

show_volatility = st.sidebar.checkbox("Show Volatility Chart", True)
show_distribution = st.sidebar.checkbox("Show Regime Distribution", True)
uploaded_file = st.sidebar.file_uploader("Upload CSV (optional)", type=["csv"])
uploaded_df = None
uploaded_date_col = None
uploaded_price_col = None

if uploaded_file is not None:
    uploaded_df = normalize_columns(pd.read_csv(uploaded_file))
    numeric_columns = [
        col
        for col in uploaded_df.columns
        if pd.to_numeric(uploaded_df[col], errors="coerce").notna().any()
    ]
    default_date_col = find_column(uploaded_df, "Date") or uploaded_df.columns[0]
    default_price_col = find_column(uploaded_df, ["Close", "Price", "AdjClose"]) or (
        numeric_columns[0] if numeric_columns else uploaded_df.columns[0]
    )
    uploaded_date_col = st.sidebar.selectbox(
        "CSV date column",
        list(uploaded_df.columns),
        index=list(uploaded_df.columns).index(default_date_col),
    )
    uploaded_price_col = st.sidebar.selectbox(
        "CSV price column",
        list(uploaded_df.columns),
        index=list(uploaded_df.columns).index(default_price_col),
    )

if not selected_features:
    st.error("Select at least one clustering feature.")
    st.stop()

try:
    df = load_price_data(
        ticker,
        start_date,
        end_date,
        uploaded_df=uploaded_df,
        date_column=uploaded_date_col,
        price_column=uploaded_price_col,
    )
    df, regime_labels = detect_regimes(
        df,
        algorithm,
        num_regimes,
        rolling_window,
        rsi_window,
        selected_features,
        dbscan_eps,
        dbscan_min_samples,
    )
except Exception as exc:
    st.error(f"Unable to run regime detection: {exc}")
    st.stop()

colors = regime_colors(df["RegimeLabel"])
ordered_labels = [label for label in LABEL_ORDER + ["Noise"] if label in df["RegimeLabel"].dropna().unique()]

st.subheader(f"Market Regime Analysis using {algorithm}: {ticker}")
fig_price = px.line(
    df,
    x="Date",
    y="Close",
    color="RegimeLabel",
    category_orders={"RegimeLabel": ordered_labels},
    color_discrete_map=colors,
    title=f"{ticker} Price and ML-Detected Market Regimes",
)
st.plotly_chart(fig_price, use_container_width=True)

tabs = st.tabs(
    [
        "Market View",
        "Transitions",
        "Risk Metrics",
        "Persistence",
        "Ticker Comparison",
    ]
)

with tabs[0]:
    col1, col2 = st.columns(2)
    if show_volatility:
        with col1:
            st.subheader("Rolling Volatility by Regime")
            fig_vol = px.line(
                df,
                x="Date",
                y="Volatility",
                color="RegimeLabel",
                category_orders={"RegimeLabel": ordered_labels},
                color_discrete_map=colors,
            )
            st.plotly_chart(fig_vol, use_container_width=True)

    if show_distribution:
        with col2:
            st.subheader("Regime Distribution")
            regime_counts = df["RegimeLabel"].value_counts().reindex(ordered_labels, fill_value=0)
            fig_bar = px.bar(
                x=regime_counts.index,
                y=regime_counts.values,
                color=regime_counts.index,
                color_discrete_map=colors,
                labels={"x": "Regime", "y": "Trading Days"},
            )
            st.plotly_chart(fig_bar, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Daily Returns")
        fig_return = px.line(
            df,
            x="Date",
            y="Return",
            color="RegimeLabel",
            category_orders={"RegimeLabel": ordered_labels},
            color_discrete_map=colors,
        )
        st.plotly_chart(fig_return, use_container_width=True)

    with col4:
        st.subheader("Cumulative Returns")
        fig_cum = px.line(
            df,
            x="Date",
            y="CumulativeReturn",
            color="RegimeLabel",
            category_orders={"RegimeLabel": ordered_labels},
            color_discrete_map=colors,
        )
        st.plotly_chart(fig_cum, use_container_width=True)

    st.subheader("Feature Snapshot")
    snapshot = df[
        ["Date", "Close", "Return", "Volatility", "RSI", "MACrossover", "Momentum20D", "RegimeLabel"]
    ].tail(20).copy()
    numeric_cols = snapshot.select_dtypes(include=np.number).columns
    snapshot[numeric_cols] = snapshot[numeric_cols].round(4)
    st.dataframe(snapshot, use_container_width=True)

with tabs[1]:
    st.subheader("Regime Transition Heatmap")
    transitions = transition_matrix(df)
    if transitions.empty:
        st.info("No regime-to-regime switches detected for this selection.")
    else:
        fig_transition = px.imshow(
            transitions,
            text_auto=True,
            color_continuous_scale="RdBu",
            labels={"x": "To Regime", "y": "From Regime", "color": "Switches"},
            aspect="auto",
        )
        st.plotly_chart(fig_transition, use_container_width=True)
        st.dataframe(transitions, use_container_width=True)

with tabs[2]:
    st.subheader("Sharpe Ratio and Risk Metrics per Regime")
    metrics = risk_metrics(df, risk_free_rate)
    st.dataframe(metrics, use_container_width=True)

    fig_sharpe = px.bar(
        metrics.reset_index(),
        x="RegimeLabel",
        y="SharpeRatio",
        color="RegimeLabel",
        color_discrete_map=colors,
        labels={"RegimeLabel": "Regime"},
    )
    st.plotly_chart(fig_sharpe, use_container_width=True)

with tabs[3]:
    st.subheader("Regime Persistence Analysis")
    persistence = persistence_table(df)
    st.dataframe(persistence, use_container_width=True)

    fig_persistence = px.bar(
        persistence.reset_index(),
        x="RegimeLabel",
        y="AverageDays",
        color="RegimeLabel",
        color_discrete_map=colors,
        labels={"RegimeLabel": "Regime", "AverageDays": "Average Run Length (days)"},
    )
    st.plotly_chart(fig_persistence, use_container_width=True)

with tabs[4]:
    st.subheader("Multiple Tickers Comparison")
    parsed_tickers = [item.strip().upper() for item in comparison_tickers.split(",") if item.strip()]
    if not parsed_tickers:
        st.info("Add comma-separated tickers in the sidebar to compare regimes.")
    else:
        comparison = compare_tickers(
            parsed_tickers,
            start_date,
            end_date,
            algorithm,
            num_regimes,
            rolling_window,
            rsi_window,
            selected_features,
            dbscan_eps,
            dbscan_min_samples,
            risk_free_rate,
        )
        st.dataframe(comparison, use_container_width=True)

        chart_data = comparison[comparison["Regime"] != "Error"].copy()
        if not chart_data.empty:
            fig_compare = px.bar(
                chart_data,
                x="Ticker",
                y="SharpeRatio",
                color="Regime",
                barmode="group",
                color_discrete_map=PALETTE,
                title="Sharpe Ratio by Regime Across Tickers",
            )
            st.plotly_chart(fig_compare, use_container_width=True)
