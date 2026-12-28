import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import classification_report, accuracy_score
from xgboost import XGBClassifier

PROCESSED_DIR = Path("data/processed")
INPUT_FILE = PROCESSED_DIR / "phase3_features.csv"

def main():
    df = pd.read_csv(INPUT_FILE)
    df["T0_Date"] = pd.to_datetime(df["T0_Date"])
    df = df.sort_values("T0_Date").reset_index(drop=True)

    # Encode target labels
    label_map = {"SELL": 0, "HOLD": 1, "BUY": 2}
    inv_label_map = {v: k for k, v in label_map.items()}
    df["y"] = df["Signal"].map(label_map)

    # Numeric + categorical features
    num_cols = ["Beta_1Y", "Pre_30d_Return", "Pre_14d_Vol", "Log_Affected", "Month", "Is_Monsoon"]
    cat_cols = ["Disaster_Type", "Sector", "Impact_Type"]

    X = pd.get_dummies(df[num_cols + cat_cols], columns=cat_cols, drop_first=False)
    y = df["y"]

    # Strict Time-Based Split (No Data Leakage!)
    split_date = pd.Timestamp("2021-01-01")
    train_mask = df["T0_Date"] < split_date
    test_mask = df["T0_Date"] >= split_date

    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]
    test_df = df[test_mask].copy()

    print(f"Train rows (before 2021): {len(X_train)}")
    print(f"Test rows  (2021+):       {len(X_test)}\n")

    # Baseline XGBoost Model
    model = XGBClassifier(
        n_estimators=150,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="mlogloss"
    )
    model.fit(X_train, y_train)

    # Predictions
    preds = model.predict(X_test)
    test_df["Pred_Signal"] = [inv_label_map[p] for p in preds]

    print("=== Model Evaluation (Unseen 2021+ Data) ===")
    print(f"Accuracy: {accuracy_score(y_test, preds):.2%}")
    print(classification_report(y_test, preds, target_names=["SELL", "HOLD", "BUY"]))

    # === Simple Realistic Backtest ===
    # Cost per round-trip trade: 0.2% (brokerage + STT + slippage)
    COST = 0.002
    trades = []

    for _, row in test_df.iterrows():
        sig = row["Pred_Signal"]
        ret = row["Stock_Ret_30d"]
        if sig == "BUY":
            net_ret = ret - COST
            trades.append(net_ret)
        elif sig == "SELL":
            net_ret = (-ret) - COST
            trades.append(net_ret)
        # HOLD = no trade taken

    print("=== Backtest Results (BUY & SELL Signals Only) ===")
    if len(trades) == 0:
        print("No BUY/SELL trades triggered.")
        return

    trades = np.array(trades)
    win_rate = np.mean(trades > 0)
    avg_ret = np.mean(trades)
    equity_curve = np.cumprod(1 + trades)
    cum_ret = equity_curve[-1] - 1

    # Max Drawdown
    running_max = np.maximum.accumulate(equity_curve)
    drawdowns = (equity_curve - running_max) / running_max
    max_dd = np.min(drawdowns)

    print(f"Total Trades Taken:     {len(trades)}")
    print(f"Win Rate:               {win_rate:.2%}")
    print(f"Avg Net Return / Trade: {avg_ret:.2%}")
    print(f"Cumulative Return:      {cum_ret:.2%}")
    print(f"Max Drawdown:           {max_dd:.2%}")

    # Save test predictions for inspection
    out_preds = PROCESSED_DIR / "phase4_test_predictions.csv"
    test_df[["T0_Date", "State", "Disaster_Type", "NSE_Ticker", "Stock_Ret_30d", "Signal", "Pred_Signal"]].to_csv(out_preds, index=False)
    print(f"\nSaved predictions to {out_preds}")

if __name__ == "__main__":
    main()