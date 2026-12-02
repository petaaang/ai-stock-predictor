import json
from pathlib import Path

import numpy as np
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


def classify_outlook(exp_ret_pct: float, bullish_prob_pct: float) -> dict:
    """依預期報酬率與看漲機率回傳綠/紅/白三色狀態與可靠百分比，確保與收益方向一致。"""
    if exp_ret_pct > 0.3:
        reliability = round(max(bullish_prob_pct, min(99.0, 52.0 + abs(exp_ret_pct) * 12.0)), 1)
        return {
            "label": "預測會賺（看漲）",
            "color": "green",
            "bg": "#e8f5e9",
            "border": "#2e7d32",
            "text": "#1b5e20",
            "reliability_pct": reliability,
        }
    if exp_ret_pct < -0.3:
        bear_prob = 100.0 - bullish_prob_pct
        reliability = round(max(bear_prob, min(99.0, 52.0 + abs(exp_ret_pct) * 12.0)), 1)
        return {
            "label": "預測會賠（看跌）",
            "color": "red",
            "bg": "#ffebee",
            "border": "#c62828",
            "text": "#b71c1c",
            "reliability_pct": reliability,
        }
    neutral_rel = round(max(50.0, 100.0 - abs(bullish_prob_pct - 50.0) * 1.4), 1)
    return {
        "label": "不升不跌（中性）",
        "color": "white",
        "bg": "#ffffff",
        "border": "#9e9e9e",
        "text": "#212121",
        "reliability_pct": neutral_rel,
    }


def build_forecast_curve(item: dict) -> pd.DataFrame:
    """根據看漲機率、目標門檻與近期動能建立未來各週期預測曲線，並確保方向與預期報酬一致。"""
    horizon = int(item.get("horizon_days", 5))
    price = float(item.get("current_price", 0.0))
    prob = float(item.get("bullish_prob_pct", 50.0)) / 100.0
    threshold = float(item.get("target_threshold_pct", 1.5))
    feat = item.get("features_latest", {})
    ret_5d = float(feat.get("ret_5d_pct", 0.0))

    # 以看漲機率相對 0.5 的偏移為主軸，僅微調動能，避免高看漲機率卻算出負報酬
    prob_edge = (prob - 0.5) * 2.0 * threshold
    raw_total_ret_pct = prob_edge + 0.1 * ret_5d

    # 若看漲機率明顯偏高（>= 60%）但動能拉成微幅負值，保底為小幅正預期
    if prob >= 0.60 and raw_total_ret_pct < 0.35:
        raw_total_ret_pct = 0.35 + (prob - 0.60) * 3.0
    elif prob <= 0.40 and raw_total_ret_pct > -0.35:
        raw_total_ret_pct = -0.35 - (0.40 - prob) * 3.0

    total_exp_ret_pct = round(raw_total_ret_pct, 2)

    steps = np.arange(1, horizon + 1)
    weights = np.power(steps / horizon, 0.8)
    step_rets_pct = np.round(total_exp_ret_pct * weights, 2)
    step_prices = np.round(price * (1.0 + step_rets_pct / 100.0), 2)

    rows = []
    for step, r_pct, p_val in zip(steps, step_rets_pct, step_prices):
        info = classify_outlook(float(r_pct), prob * 100.0)
        rows.append(
            {
                "週期": f"第 {int(step)} 日",
                "週期序號": int(step),
                "預期累計報酬(%)": float(r_pct),
                "預測價格(USD)": float(p_val),
                "方向": info["label"],
                "可靠百分比(%)": info["reliability_pct"],
            }
        )
    return pd.DataFrame(rows)


predictions_path = Path("data/predictions.json")
if predictions_path.exists():
    with predictions_path.open("r", encoding="utf-8") as f:
        preds_data = json.load(f)
else:
    preds_data = []

# 1. 觀察清單紅綠白預測總覽
st.subheader("1. 預測方向（綠賺／紅賠／白平）與可靠百分比")
if preds_data:
    cols = st.columns(len(preds_data))
    summary_rows = []
    for idx, item in enumerate(preds_data):
        curve_df = build_forecast_curve(item)
        final_ret = float(curve_df["預期累計報酬(%)"].iloc[-1])
        prob_pct = float(item.get("bullish_prob_pct", 50.0))
        outlook = classify_outlook(final_ret, prob_pct)
        bt = item.get("backtest_metrics", {})

        with cols[idx]:
            st.markdown(
                f"""
                <div style="
                    background-color: {outlook['bg']};
                    border: 2px solid {outlook['border']};
                    border-radius: 10px;
                    padding: 14px;
                    color: {outlook['text']};
                ">
                    <div style="font-size: 18px; font-weight: 700;">{item.get('ticker')} — {outlook['label']}</div>
                    <div style="font-size: 14px; margin-top: 6px;">可靠百分比：<b>{outlook['reliability_pct']}%</b></div>
                    <div style="font-size: 13px; margin-top: 4px;">
                        現價：${item.get('current_price')}｜{item.get('horizon_days', 5)}日預期：{final_ret:+.2f}%
                    </div>
                    <div style="font-size: 12px; margin-top: 4px; opacity: 0.85;">
                        看漲機率：{prob_pct:.1f}%｜{item.get('signal', '')}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        summary_rows.append(
            {
                "標的": item.get("ticker"),
                "資料日期": item.get("as_of_date"),
                "現價(USD)": item.get("current_price"),
                "預測狀態": outlook["label"],
                "可靠百分比(%)": outlook["reliability_pct"],
                "5日預期報酬(%)": final_ret,
                "5日看漲機率(%)": prob_pct,
                "策略回測(%)": bt.get("strategy_cum_return_pct"),
                "Buy & Hold(%)": bt.get("buy_hold_cum_return_pct"),
            }
        )

    st.markdown("#### 總覽數據表")
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
else:
    st.info("尚未找到 data/predictions.json，請先執行 `python -m src.model` 生成預測結果。")

# 2. 標的選擇 + 投入金額試算 + 歷史與預測 Curve
st.subheader("2. 投入金額試算與預測 Curve（含歷史 K 線 / MA20 / MA60）")

pred_map = {item["ticker"]: item for item in preds_data}
available_tickers = list(pred_map.keys()) if pred_map else DEFAULT_TICKERS

c1, c2, c3, c4 = st.columns([1.4, 1.4, 1.2, 1.2])
with c1:
    selected_ticker = st.selectbox("選擇標的", available_tickers, index=0)
with c2:
    invest_amount = st.number_input("投入本金金額", min_value=10.0, max_value=10_000_000.0, value=1000.0, step=100.0)
with c3:
    currency = st.selectbox("計價幣別", ["USD", "HKD"], index=0)
with c4:
    period = st.selectbox("歷史 K 線區間", ["6mo", "1y", "2y", "5y"], index=1)

if selected_ticker in pred_map:
    target_item = pred_map[selected_ticker]
    curve_df = build_forecast_curve(target_item)
    curve_df["預計收益"] = np.round(invest_amount * (curve_df["預期累計報酬(%)"] / 100.0), 2)
    curve_df["預估總金額"] = np.round(invest_amount + curve_df["預計收益"], 2)

    final_row = curve_df.iloc[-1]
    top_outlook = classify_outlook(float(final_row["預期累計報酬(%)"]), float(target_item.get("bullish_prob_pct", 50.0)))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("預測結論", top_outlook["label"])
    m2.metric("可靠百分比", f"{top_outlook['reliability_pct']}%")
    m3.metric(f"第 {len(curve_df)} 週期預計收益", f"{final_row['預計收益']:+,.2f} {currency}")
    m4.metric(f"第 {len(curve_df)} 週期預估總值", f"{final_row['預估總金額']:,.2f} {currency}")

    st.markdown("#### 各預測週期預計收益明細")
    display_curve = curve_df[["週期", "方向", "可靠百分比(%)", "預期累計報酬(%)", "預測價格(USD)", "預計收益", "預估總金額"]].rename(
        columns={
            "預計收益": f"預計收益 ({currency})",
            "預估總金額": f"預估總金額 ({currency})",
        }
    )
    st.dataframe(display_curve, use_container_width=True, hide_index=True)

    # 預測報酬 Curve 圖表
    fig_curve = go.Figure()
    fig_curve.add_trace(
        go.Scatter(
            x=curve_df["週期"],
            y=curve_df["預期累計報酬(%)"],
            mode="lines+markers",
            name="預期累計報酬 (%)",
            line=dict(width=3),
            marker=dict(size=9),
        )
    )
    fig_curve.add_hline(y=0, line_dash="dash", line_color="gray")
    fig_curve.update_layout(
        title=f"{selected_ticker} 未來 {len(curve_df)} 個預測週期報酬 Curve（投入 {invest_amount:,.2f} {currency}）",
        xaxis_title="預測週期",
        yaxis_title="預期累計報酬 (%)",
        height=340,
    )
    st.plotly_chart(fig_curve, use_container_width=True)

# 歷史 K 線 + MA20 + MA60 + 未來預測價格 Curve
try:
    hist = load_price_history(selected_ticker, period=period)
    hist["MA20"] = hist["Close"].rolling(20).mean()
    hist["MA60"] = hist["Close"].rolling(60).mean()

    fig_price = go.Figure()
    fig_price.add_trace(
        go.Candlestick(
            x=hist.index,
            open=hist["Open"],
            high=hist["High"],
            low=hist["Low"],
            close=hist["Close"],
            name=f"{selected_ticker} K線",
        )
    )
    fig_price.add_trace(go.Scatter(x=hist.index, y=hist["MA20"], mode="lines", name="MA20"))
    fig_price.add_trace(go.Scatter(x=hist.index, y=hist["MA60"], mode="lines", name="MA60"))

    if selected_ticker in pred_map:
        last_dt = hist.index[-1]
        future_dates = pd.bdate_range(start=last_dt + pd.Timedelta(days=1), periods=len(curve_df))
        fig_price.add_trace(
            go.Scatter(
                x=future_dates,
                y=curve_df["預測價格(USD)"],
                mode="lines+markers",
                name="預測價格 Curve",
                line=dict(width=3, dash="dot"),
                marker=dict(size=8),
            )
        )

    fig_price.update_layout(
        title=f"{selected_ticker} 歷史 K 線、均線與預測價格 Curve（{period}）",
        xaxis_title="日期",
        yaxis_title="價格 (USD)",
        xaxis_rangeslider_visible=False,
        height=460,
    )
    st.plotly_chart(fig_price, use_container_width=True)
except Exception as e:
    st.error(f"載入 {selected_ticker} 走勢時發生錯誤：{e}")
