from pathlib import Path
import pandas as pd

IN_PARQUET = Path("data/processed/model_table.parquet")
IN_CSV = Path("data/processed/model_table.csv")
OUT_PATH = Path("data/processed/features.parquet")

def load_model_table() -> pd.DataFrame:
    if IN_PARQUET.exists():
        return pd.read_parquet(IN_PARQUET)
    if IN_CSV.exists():
        return pd.read_csv(IN_CSV, parse_dates=["timestamp"])
    raise FileNotFoundError("Processed model_table not found. Run make_dataset.py first.")

def main() -> None:
    df = load_model_table()

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp", "price"]).sort_values("timestamp").reset_index(drop=True)

    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["month"] = df["timestamp"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    df["price_lag_1"] = df["price"].shift(1)
    df["price_lag_24"] = df["price"].shift(24)
    df["price_lag_168"] = df["price"].shift(168)

    df["price_roll_mean_24"] = df["price"].rolling(24).mean()
    df["price_roll_std_24"] = df["price"].rolling(24).std()

    base_cols = {
        "timestamp", "price",
        "hour", "day_of_week", "month", "is_weekend",
        "price_lag_1", "price_lag_24", "price_lag_168",
        "price_roll_mean_24", "price_roll_std_24",
    }

    extra_cols = [c for c in df.columns if c not in base_cols]
    for c in extra_cols:
        if pd.api.types.is_numeric_dtype(df[c]):
            df[f"{c}_lag_24"] = df[c].shift(24)

    df = df.dropna().reset_index(drop=True)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PATH, index=False)

    print(f"Saved: {OUT_PATH}")
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")
    print(df.head(3))

if __name__ == "__main__":
    main()
