import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.features import DEFAULT_TICKERS, load_price_history

st.set_page_config(
    page_title="AI Stock Predictor | DSAI Quant Dashboard",
    page_icon="📈",
    layout="wide",
)

st.title("📈 AI 量化股票分析與預測平台")
st.caption("資料來源：yfinance｜模型：LightGBM（時間序列切分）｜僅供數據分析與研究，不構成投資建議")

predictions_path = Path("data/predictions.json")
if predictions_path.exists():
    with predictions_path.open("r", encoding="utf-8") as f:
        preds_data = json.load(f)
else:
    preds_data = []

# 1. 最新預測總覽區
st.subheader("1. 觀察清單最新預測與回測對比")
if preds_data:
    summary_rows = []
    for item in preds_data:
        bt = item.get("backtest_metrics", {})
        feat = item.get("features_latest", {})
        summary_rows.append(
            {
                "標的": item.get("ticker"),
                "資料日期": item.get("as_of_date"),
                "最新收市價": item.get("current_price"),
                f"未來{item.get('horizon_days', 5)}日看漲機率(%)": item.get("bullish_prob_pct"),
                "60日回撤(%)": feat.get("drawdown_60d_pct"),
                "RSI(14)": feat.get("rsi_14"),
                "策略回測(%)": bt.get("strategy_cum_return_pct"),
                "Buy & Hold(%)": bt.get("buy_hold_cum_return_pct"),
                "超額報酬(%)": bt.get("excess_return_pct"),
                "建議": item.get("signal"),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    st.dataframe(summary_df, use_container_width=True, hide_index=True)
else:
    st.info("尚未找到 data/predictions.json，請先執行 `python -m src.model` 生成預測結果。")

# 2. 單一標的互動式走勢與均線圖
st.subheader("2. 歷史走勢與趨勢均線（MA20 / MA60）")
col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([2, 1, 1])

with col_ctrl1:
    selected_preset = st.selectbox("選擇預設標的", DEFAULT_TICKERS, index=0)
with col_ctrl2:
    custom_ticker = st.text_input("或輸入自訂代號", value="").strip().upper()
with col_ctrl3:
    period = st.selectbox("歷史區間", ["6mo", "1y", "2y", "5y"], index=2)

active_ticker = custom_ticker if custom_ticker else selected_preset

try:
    hist = load_price_history(active_ticker, period=period)
    hist["MA20"] = hist["Close"].rolling(20).mean()
    hist["MA60"] = hist["Close"].rolling(60).mean()

    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=hist.index,
            open=hist["Open"],
            high=hist["High"],
            low=hist["Low"],
            close=hist["Close"],
            name=f"{active_ticker} K線",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hist.index,
            y=hist["MA20"],
            mode="lines",
            name="MA20",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hist.index,
            y=hist["MA60"],
            mode="lines",
            name="MA60",
        )
    )
    fig.update_layout(
        title=f"{active_ticker} 股價與均線走勢（{period}）",
        xaxis_title="日期",
        yaxis_title="價格 (USD)",
        xaxis_rangeslider_visible=False,
        height=480,
    )
    st.plotly_chart(fig, use_container_width=True)
except Exception as e:
    st.error(f"載入 {active_ticker} 走勢時發生錯誤：{e}")
