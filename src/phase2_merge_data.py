import pandas as pd
import numpy as np
import yfinance as yf
from pathlib import Path

# 1. File Paths
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

EMDAT_FILE = RAW_DIR / "public_emdat_custom_request_2026-12-27_9789c642-6b32-45c8-9b72-ed583093135c.csv"
MAPPING_FILE = RAW_DIR / "state_sector_impact_data.csv"
OUTPUT_FILE = PROCESSED_DIR / "phase2_merged.csv"

# 2. Load & Clean EM-DAT Data
def load_emdat(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="latin1")
    
    # EM-DAT ke common column names handle karna
    # Missing day/month ko 1 set kar rahe hain taaki valid date bane
    df["Start Month"] = df["Start Month"].fillna(1).astype(int)
    df["Start Day"] = df["Start Day"].fillna(1).astype(int)
    df["Start_Date"] = pd.to_datetime(
        dict(year=df["Start Year"], month=df["Start Month"], day=df["Start Day"]),
        errors="coerce"
    )
    
    keep_cols = ["Start_Date", "Disaster Type", "Location", "Total Affected", "Total Damage ('000 US$)"]
    existing_cols = [c for c in keep_cols if c in df.columns]
    df = df[existing_cols].dropna(subset=["Start_Date", "Location"]).copy()
    
    # Rename for clean usage
    df = df.rename(columns={
        "Disaster Type": "Disaster_Type",
        "Total Affected": "Total_Affected",
        "Total Damage ('000 US$)": "Total_Damage_USD_k"
    })
    return df

# 3. Match Disaster Locations with Mapping Table
def map_disasters_to_stocks(disasters_df: pd.DataFrame, mapping_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, d_row in disasters_df.iterrows():
        loc_text = str(d_row["Location"]).lower()
        for _, m_row in mapping_df.iterrows():
            if m_row["State"].lower() in loc_text:
                rows.append({
                    "Start_Date": d_row["Start_Date"],
                    "State": m_row["State"],
                    "Disaster_Type": d_row["Disaster_Type"],
                    "Total_Affected": d_row.get("Total_Affected", np.nan),
                    "Total_Damage_USD_k": d_row.get("Total_Damage_USD_k", np.nan),
                    "Sector": m_row["Sector"],
                    "NSE_Ticker": m_row["NSE_Ticker"],
                    "Impact_Type": m_row["Impact_Type"]
                })
    return pd.DataFrame(rows)

# 4. Pull Stock + NIFTY 50 Prices from yfinance
def fetch_market_data(tickers: list, start="2004-01-01", end="2026-01-01") -> pd.DataFrame:
    all_tickers = list(set(tickers + ["^NSEI"]))
    print(f"Downloading data for {len(all_tickers)} tickers...")
    data = yf.download(all_tickers, start=start, end=end, auto_adjust=True, progress=False)
    # Sirf 'Close' prices rakh rahe hain
    close_prices = data["Close"].copy()
    close_prices.index = pd.to_datetime(close_prices.index)
    return close_prices

# 5. Align Trading Dates (Weekend/Holiday Fix) & Extract T0, T+7, T+30 Prices
def merge_with_prices(mapped_df: pd.DataFrame, prices_df: pd.DataFrame) -> pd.DataFrame:
    trading_days = prices_df.index.sort_values()
    merged_rows = []

    for _, row in mapped_df.iterrows():
        event_date = row["Start_Date"]
        ticker = row["NSE_Ticker"]

        if ticker not in prices_df.columns:
            continue

        # Weekend/holiday hai toh agla trading day T0 hoga
        idx = trading_days.searchsorted(event_date, side="left")
        if idx >= len(trading_days) or (idx + 30) >= len(trading_days):
            continue

        t0_date = trading_days[idx]
        t7_date = trading_days[idx + 7]
        t30_date = trading_days[idx + 30]

        p_t0 = prices_df.loc[t0_date, ticker]
        p_t7 = prices_df.loc[t7_date, ticker]
        p_t30 = prices_df.loc[t30_date, ticker]

        n_t0 = prices_df.loc[t0_date, "^NSEI"]
        n_t7 = prices_df.loc[t7_date, "^NSEI"]
        n_t30 = prices_df.loc[t30_date, "^NSEI"]

        # Skip agar us time stock listed hi nahi tha (e.g., ICICIGI before 2017)
        if pd.isna(p_t0) or pd.isna(p_t30) or pd.isna(n_t0):
            continue

        merged_rows.append({
            **row.to_dict(),
            "T0_Date": t0_date.strftime("%Y-%m-%d"),
            "Price_T0": round(float(p_t0), 2),
            "Price_T7": round(float(p_t7), 2),
            "Price_T30": round(float(p_t30), 2),
            "NIFTY_T0": round(float(n_t0), 2),
            "NIFTY_T7": round(float(n_t7), 2),
            "NIFTY_T30": round(float(n_t30), 2),
        })

    return pd.DataFrame(merged_rows)

if __name__ == "__main__":
    disasters_df = load_emdat(EMDAT_FILE)
    mapping_df = pd.read_csv(MAPPING_FILE)
    
    mapped_df = map_disasters_to_stocks(disasters_df, mapping_df)
    print(f"Total disaster-stock pairs found: {len(mapped_df)}")
    
    tickers = mapping_df["NSE_Ticker"].unique().tolist()
    prices_df = fetch_market_data(tickers)
    
    final_df = merge_with_prices(mapped_df, prices_df)
    final_df.to_csv(OUTPUT_FILE, index=False)
    
    print(f"Done! Saved {len(final_df)} clean rows to {OUTPUT_FILE}")
    print(final_df.head())