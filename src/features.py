import numpy as np
import pandas as pd
import yfinance as yf

DEFAULT_TICKERS = ["SPY", "QQQ", "NVDA", "AAPL"]
FEATURE_COLS = [
    "ret_1d",
    "ret_5d",
    "ma20_gap",
    "ma20_ma60_ratio",
    "vol_20d_ann",
    "drawdown_60d",
    "rsi_14",
]


def load_price_history(ticker: str, period: str = "5y") -> pd.DataFrame:
    """下載歷史日線資料並統一欄位格式。"""
    df = yf.download(ticker, period=period, auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"無法取得 {ticker} 的歷史數據，請檢查網路或股票代號。")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index().dropna(subset=["Close"])
    return df


def build_features(
    df: pd.DataFrame,
    horizon_days: int = 5,
    target_return_threshold: float = 0.015,
) -> pd.DataFrame:
    """建立平穩化技術/風險特徵與未來 N 日超額/門檻目標。"""
    out = df.copy()
    close = out["Close"]

    # 1. 短期報酬率
    out["ret_1d"] = close.pct_change(1)
    out["ret_5d"] = close.pct_change(5)

    # 2. 均線趨勢特徵
    ma20 = close.rolling(20).mean()
    ma60 = close.rolling(60).mean()
    out["ma20_gap"] = (close - ma20) / ma20
    out["ma20_ma60_ratio"] = (ma20 / ma60) - 1.0

    # 3. 波動率與回撤
    out["vol_20d_ann"] = out["ret_1d"].rolling(20).std() * np.sqrt(252)
    rolling_max_60 = close.rolling(60).max()
    out["drawdown_60d"] = (close - rolling_max_60) / rolling_max_60

    # 4. 14 日 RSI
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    out["rsi_14"] = 100.0 - (100.0 / (1.0 + rs))

    # 5. 目標變數：未來 horizon_days 交易日報酬是否超過門檻
    future_ret = close.shift(-horizon_days) / close - 1.0
    out["future_ret_nd"] = future_ret
    out["target"] = np.where(
        future_ret.notna(),
        (future_ret > target_return_threshold).astype(float),
        np.nan,
    )

    return out


if __name__ == "__main__":
    for t in DEFAULT_TICKERS:
        raw = load_price_history(t, period="2y")
        feat = build_features(raw)
        valid_rows = feat.dropna(subset=FEATURE_COLS + ["target"])
        latest_row = feat[FEATURE_COLS].dropna().iloc[-1]
        print(
            f"{t} | 可訓練樣本數: {len(valid_rows)} | "
            f"最新收市: {raw['Close'].iloc[-1]:.2f} | "
            f"60日回撤: {latest_row['drawdown_60d']*100:.2f}% | "
            f"RSI(14): {latest_row['rsi_14']:.1f}"
        )
