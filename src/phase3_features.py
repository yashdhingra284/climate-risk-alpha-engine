import pandas as pd
import numpy as np
import yfinance as yf
from pathlib import Path

PROCESSED_DIR = Path("data/processed")
INPUT_FILE = PROCESSED_DIR / "phase2_merged.csv"
OUTPUT_FILE = PROCESSED_DIR / "phase3_features.csv"

def fetch_daily_returns(tickers: list, start="2003-01-01", end="2026-01-01") -> pd.DataFrame:
    all_tickers = list(set(tickers + ["^NSEI"]))
    print(f"Downloading daily history for {len(all_tickers)} tickers...")
    data = yf.download(all_tickers, start=start, end=end, auto_adjust=True, progress=False)
    close = data["Close"].copy()
    close.index = pd.to_datetime(close.index)
    return close

def build_features(df: pd.DataFrame, close_df: pd.DataFrame) -> pd.DataFrame:
    returns_df = close_df.pct_change()
    trading_days = close_df.index.sort_values()

    rows = []
    for _, row in df.iterrows():
        ticker = row["NSE_Ticker"]
        t0 = pd.to_datetime(row["T0_Date"])

        if ticker not in close_df.columns or "^NSEI" not in close_df.columns:
            continue

        idx = trading_days.searchsorted(t0, side="left")
        # Need at least 252 trading days before T0 for 1Y Beta
        if idx < 252:
            continue

        past_window = returns_df.iloc[idx - 252 : idx]
        stock_past = past_window[ticker].dropna()
        nifty_past = past_window["^NSEI"].reindex(stock_past.index).dropna()
        stock_past = stock_past.reindex(nifty_past.index)

        if len(stock_past) < 120 or nifty_past.var() == 0:
            continue

        # 1. 1-Year Beta vs NIFTY 50 (strictly pre-disaster)
        beta = np.cov(stock_past, nifty_past)[0, 1] / np.var(nifty_past)

        # 2. Pre-disaster momentum (T-30 to T-1) & 14-day volatility
        p_t1 = close_df.iloc[idx - 1][ticker]
        p_t30_pre = close_df.iloc[idx - 31][ticker]
        if pd.isna(p_t1) or pd.isna(p_t30_pre) or p_t30_pre == 0:
            continue
        pre_30d_ret = (p_t1 - p_t30_pre) / p_t30_pre
        pre_14d_vol = returns_df.iloc[idx - 14 : idx][ticker].std() * np.sqrt(252)

        # 3. Actual 30-day forward returns
        stock_ret_30d = (row["Price_T30"] - row["Price_T0"]) / row["Price_T0"]
        nifty_ret_30d = (row["NIFTY_T30"] - row["NIFTY_T0"]) / row["NIFTY_T0"]

        # 4. Locked Phase 1 Target: Beta-Adjusted Alpha + Absolute Filter
        beta_adj_alpha = stock_ret_30d - (beta * nifty_ret_30d)

        if beta_adj_alpha > 0.03 and stock_ret_30d > 0.01:
            signal = "BUY"
        elif beta_adj_alpha < -0.03 and stock_ret_30d < -0.01:
            signal = "SELL"
        else:
            signal = "HOLD"

        month = t0.month
        rows.append({
            **row.to_dict(),
            "Beta_1Y": round(float(beta), 3),
            "Pre_30d_Return": round(float(pre_30d_ret), 4),
            "Pre_14d_Vol": round(float(pre_14d_vol), 4),
            "Month": month,
            "Is_Monsoon": int(month in [6, 7, 8, 9]),
            "Stock_Ret_30d": round(float(stock_ret_30d), 4),
            "NIFTY_Ret_30d": round(float(nifty_ret_30d), 4),
            "Beta_Adj_Alpha_30d": round(float(beta_adj_alpha), 4),
            "Signal": signal,
        })

    out_df = pd.DataFrame(rows)

    # Clean & log-scale Total_Affected
    if "Total_Affected" in out_df.columns:
        med = out_df["Total_Affected"].median()
        out_df["Log_Affected"] = np.log1p(out_df["Total_Affected"].fillna(med if not pd.isna(med) else 0))
    else:
        out_df["Log_Affected"] = 0.0

    return out_df

if __name__ == "__main__":
    df = pd.read_csv(INPUT_FILE)
    tickers = df["NSE_Ticker"].unique().tolist()
    close_df = fetch_daily_returns(tickers)

    feat_df = build_features(df, close_df)
    feat_df.to_csv(OUTPUT_FILE, index=False)

    print(f"Done! Saved {len(feat_df)} feature-engineered rows to {OUTPUT_FILE}")
    print("\nSignal distribution:")
    print(feat_df["Signal"].value_counts())
    print("\nSample:")
    print(feat_df[["T0_Date", "State", "NSE_Ticker", "Beta_1Y", "Beta_Adj_Alpha_30d", "Signal"]].head())