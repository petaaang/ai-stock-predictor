import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import precision_score

from src.features import DEFAULT_TICKERS, FEATURE_COLS, build_features, load_price_history


def evaluate_simple_backtest(
    test_df: pd.DataFrame,
    proba_up: np.ndarray,
    prob_threshold: float = 0.55,
    horizon_days: int = 5,
) -> dict:
    """在測試集上做簡易非重疊區間回測，並與 Buy & Hold 基準比較。"""
    valid_mask = test_df["future_ret_nd"].notna().to_numpy()
    test_sub = test_df.iloc[valid_mask].copy()
    probs_sub = proba_up[valid_mask]

    future_rets = test_sub["future_ret_nd"].to_numpy()
    signals = probs_sub >= prob_threshold

    # 策略：僅在模型看漲機率達標時進場持有 horizon_days
    strategy_rets = np.where(signals, future_rets, 0.0)

    # 以每 horizon_days 抽樣一次近似非重疊持有期，避免重疊窗口放大統計量
    step_indices = np.arange(0, len(future_rets), horizon_days)
    bh_step_rets = future_rets[step_indices]
    strat_step_rets = strategy_rets[step_indices]
    sig_step = signals[step_indices]

    bh_cum_return = float(np.prod(1.0 + bh_step_rets) - 1.0) if len(bh_step_rets) > 0 else 0.0
    strat_cum_return = float(np.prod(1.0 + strat_step_rets) - 1.0) if len(strat_step_rets) > 0 else 0.0

    trade_count = int(np.sum(sig_step))
    win_rate = (
        float(np.mean(bh_step_rets[sig_step] > 0.0)) if np.any(sig_step) else 0.0
    )

    return {
        "prob_threshold": prob_threshold,
        "test_trades": trade_count,
        "signal_win_rate_pct": round(win_rate * 100.0, 2),
        "strategy_cum_return_pct": round(strat_cum_return * 100.0, 2),
        "buy_hold_cum_return_pct": round(bh_cum_return * 100.0, 2),
        "excess_return_pct": round((strat_cum_return - bh_cum_return) * 100.0, 2),
    }


def train_and_predict_ticker(
    ticker: str,
    period: str = "5y",
    horizon_days: int = 5,
    target_return_threshold: float = 0.015,
    prob_threshold: float = 0.55,
) -> dict:
    """訓練單一標的 LightGBM 模型，輸出回測指標與最新預測。"""
    raw_df = load_price_history(ticker, period=period)
    feat_df = build_features(
        raw_df,
        horizon_days=horizon_days,
        target_return_threshold=target_return_threshold,
    )

    # 可訓練資料（排除 target 為 NaN 的尾端列）
    trainable_df = feat_df.dropna(subset=FEATURE_COLS + ["target"]).copy()
    if len(trainable_df) < 150:
        raise ValueError(f"{ticker} 有效訓練樣本不足（僅 {len(trainable_df)} 筆）。")

    # 嚴格依時間順序 80/20 切分
    split_idx = int(len(trainable_df) * 0.8)
    train_df = trainable_df.iloc[:split_idx]
    test_df = trainable_df.iloc[split_idx:]

    X_train = train_df[FEATURE_COLS]
    y_train = train_df["target"].astype(int)
    X_test = test_df[FEATURE_COLS]
    y_test = test_df["target"].astype(int)

    model = LGBMClassifier(
        n_estimators=120,
        learning_rate=0.03,
        num_leaves=15,
        max_depth=4,
        subsample_for_bin=200,
        min_child_samples=20,
        random_state=42,
        verbose=-1,
    )
    model.fit(X_train, y_train)

    test_probs = model.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= prob_threshold).astype(int)
    test_precision = float(precision_score(y_test, test_preds, zero_division=0))

    backtest = evaluate_simple_backtest(
        test_df=test_df,
        proba_up=test_probs,
        prob_threshold=prob_threshold,
        horizon_days=horizon_days,
    )

    # 取得最新一筆完整特徵列做未來預測
    latest_valid_df = feat_df.dropna(subset=FEATURE_COLS)
    latest_row = latest_valid_df.iloc[-1]
    latest_prob_up = float(model.predict_proba(latest_row[FEATURE_COLS].to_frame().T)[0][1])

    # 簡易風控狀態判斷：60日回撤過深或年化波動率過高時提示謹慎
    vol_ann = float(latest_row["vol_20d_ann"])
    dd_60d = float(latest_row["drawdown_60d"])
    if latest_prob_up >= prob_threshold and dd_60d > -0.15 and vol_ann < 0.45:
        action_hint = "偏多觀察 / 分批試單"
    elif dd_60d <= -0.20 or vol_ann >= 0.50:
        action_hint = "高波動或深度回撤 / 控制倉位"
    else:
        action_hint = "中性觀望 / 維持定投節奏"

    return {
        "ticker": ticker,
        "as_of_date": str(latest_row.name.date()),
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "current_price": round(float(latest_row["Close"]), 2),
        "horizon_days": horizon_days,
        "target_threshold_pct": round(target_return_threshold * 100.0, 2),
        "bullish_prob_pct": round(latest_prob_up * 100.0, 2),
        "signal": action_hint,
        "features_latest": {
            "ret_1d_pct": round(float(latest_row["ret_1d"]) * 100.0, 2),
            "ret_5d_pct": round(float(latest_row["ret_5d"]) * 100.0, 2),
            "ma20_gap_pct": round(float(latest_row["ma20_gap"]) * 100.0, 2),
            "ma20_ma60_ratio_pct": round(float(latest_row["ma20_ma60_ratio"]) * 100.0, 2),
            "vol_20d_ann_pct": round(vol_ann * 100.0, 2),
            "drawdown_60d_pct": round(dd_60d * 100.0, 2),
            "rsi_14": round(float(latest_row["rsi_14"]), 1),
        },
        "backtest_metrics": {
            "test_precision_pct": round(test_precision * 100.0, 2),
            **backtest,
        },
    }


def run_batch_predictions(
    tickers: list[str] | None = None,
    output_path: str = "data/predictions.json",
) -> list[dict]:
    """批次執行多檔標的預測並寫入 JSON 檔案。"""
    target_tickers = tickers or DEFAULT_TICKERS
    results = [train_and_predict_ticker(t) for t in target_tickers]

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    return results


if __name__ == "__main__":
    preds = run_batch_predictions()
    for item in preds:
        bt = item["backtest_metrics"]
        print(
            f"{item['ticker']} ({item['as_of_date']}) | "
            f"收市: {item['current_price']} | "
            f"5日漲>{item['target_threshold_pct']}%機率: {item['bullish_prob_pct']}% | "
            f"策略回測: {bt['strategy_cum_return_pct']}% vs B&H: {bt['buy_hold_cum_return_pct']}% | "
            f"建議: {item['signal']}"
        )
