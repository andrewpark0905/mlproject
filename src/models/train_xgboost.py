from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from xgboost import XGBRegressor

FEATURES_PARQUET = Path("data/processed/features.parquet")
FEATURES_CSV = Path("data/processed/features.csv")

MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")

OUT_MODEL = MODELS_DIR / "xgb_price.joblib"
OUT_METRICS = REPORTS_DIR / "xgb_metrics.txt"
OUT_PRED_CSV = REPORTS_DIR / "xgb_predictions.csv"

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
    df = df.dropna(subset=["timestamp", "price"]).sort_values("timestamp").reset_index(drop=True)

    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    drop_cols = {"timestamp", "price"}
    feature_cols = [c for c in df.columns if c not in drop_cols]

    X_train = train_df[feature_cols]
    y_train = train_df["price"]
    X_test = test_df[feature_cols]
    y_test = test_df["price"]

    model = XGBRegressor(
        n_estimators=600,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=8
    )

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    test_mae = mae(y_test.to_numpy(), pred)
    test_rmse = rmse(y_test.to_numpy(), pred)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump({"model": model, "feature_cols": feature_cols}, OUT_MODEL)

    out_pred = test_df[["timestamp", "price"]].copy()
    out_pred["pred"] = pred
    out_pred.to_csv(OUT_PRED_CSV, index=False)

    metrics_text = (
        f"XGBoost evaluation\n"
        f"Train rows: {len(train_df)}   Test rows: {len(test_df)}\n"
        f"Features: {len(feature_cols)}\n"
        f"Test MAE: {test_mae:.4f}\n"
        f"Test RMSE: {test_rmse:.4f}\n"
    )
    OUT_METRICS.write_text(metrics_text, encoding="utf-8")

    print(metrics_text.strip())
    print(f"Saved model: {OUT_MODEL}")
    print(f"Saved predictions: {OUT_PRED_CSV}")

if __name__ == "__main__":
    main()
