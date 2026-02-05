from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

FEATURES_PARQUET = Path("data/processed/features.parquet")
FEATURES_CSV = Path("data/processed/features.csv")

REPORTS_DIR = Path("reports")
OUT_PRED_CSV = REPORTS_DIR / "baseline_predictions.csv"
OUT_PLOT = REPORTS_DIR / "baseline_actual_vs_pred.png"

def load_features() -> pd.DataFrame:
    if FEATURES_PARQUET.exists():
        return pd.read_parquet(FEATURES_PARQUET)
    if FEATURES_CSV.exists():
        return pd.read_csv(FEATURES_CSV, parse_dates=["timestamp"])
    raise FileNotFoundError("No features file found. Run build_features.py first.")

def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def main() -> None:
    df = load_features()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp", "price", "price_lag_24"]).sort_values("timestamp").reset_index(drop=True)

    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    test_df["pred"] = test_df["price_lag_24"]

    y_true = test_df["price"].to_numpy()
    y_pred = test_df["pred"].to_numpy()

    test_mae = mae(y_true, y_pred)
    test_rmse = rmse(y_true, y_pred)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    out = test_df[["timestamp", "price", "pred"]].copy()
    out.to_csv(OUT_PRED_CSV, index=False)

    n_plot = min(500, len(out))
    plt.figure()
    plt.plot(out["timestamp"].iloc[:n_plot], out["price"].iloc[:n_plot], label="Actual")
    plt.plot(out["timestamp"].iloc[:n_plot], out["pred"].iloc[:n_plot], label="Baseline (lag 24)")
    plt.xlabel("Time")
    plt.ylabel("Price")
    plt.title("Baseline: Actual vs Predicted (first part of test set)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_PLOT, dpi=150)
    plt.close()

    print("Baseline evaluation complete.")
    print(f"Train rows: {len(train_df)}   Test rows: {len(test_df)}")
    print(f"Test MAE: {test_mae:.4f}")
    print(f"Test RMSE: {test_rmse:.4f}")
    print(f"Saved predictions: {OUT_PRED_CSV}")
    print(f"Saved plot: {OUT_PLOT}")

if __name__ == "__main__":
    main()
