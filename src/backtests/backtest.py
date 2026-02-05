from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

PRED_PATH = Path("reports/xgb_predictions.csv")
OUT_DIR = Path("reports")
OUT_EQUITY_CSV = OUT_DIR / "equity_curve.csv"
OUT_PLOT = OUT_DIR / "equity_curve.png"

THRESH = 1.0
FEE_PER_TRADE = 0.2
NOTIONAL = 100.0

def sharpe(returns: np.ndarray) -> float:
    returns = np.asarray(returns, dtype=float)
    if returns.size == 0:
        return float("nan")
    std = returns.std(ddof=1) if returns.size > 1 else 0.0
    if std == 0.0:
        return float("nan")
    return float(returns.mean() / std * np.sqrt(24 * 365))

def max_drawdown(equity: np.ndarray) -> float:
    equity = np.asarray(equity, dtype=float)
    if equity.size == 0:
        return 0.0
    peak = np.maximum.accumulate(equity)
    dd = equity / peak - 1.0
    return float(dd.min())

def main() -> None:
    if not PRED_PATH.exists():
        raise FileNotFoundError(f"Missing predictions file: {PRED_PATH}")

    df = pd.read_csv(PRED_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp", "price", "pred"]).sort_values("timestamp").reset_index(drop=True)

    df["price_prev"] = df["price"].shift(1)
    df["pred_prev"] = df["pred"].shift(1)
    df = df.dropna(subset=["price_prev", "pred_prev"]).reset_index(drop=True)

    df["pred_delta"] = df["pred"] - df["pred_prev"]

    df["pos"] = 0
    df.loc[df["pred_delta"] > THRESH, "pos"] = 1
    df.loc[df["pred_delta"] < -THRESH, "pos"] = -1

    df["dprice"] = df["price"] - df["price_prev"]
    df["gross_pnl"] = df["pos"] * df["dprice"]

    df["trade"] = (df["pos"] != df["pos"].shift(1)).astype(int)
    df.loc[df.index[0], "trade"] = 1

    df["fees"] = df["trade"] * FEE_PER_TRADE
    df["net_pnl"] = df["gross_pnl"] - df["fees"]

    df["ret"] = df["net_pnl"] / NOTIONAL
    df["equity"] = 1.0 + df["ret"].cumsum()

    rets = df["ret"].to_numpy()
    eq = df["equity"].to_numpy()

    total_pnl = float(df["net_pnl"].sum())
    sr = sharpe(rets)
    mdd = max_drawdown(eq)
    trades = int(df["trade"].sum())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df[["timestamp", "pos", "net_pnl", "ret", "equity"]].to_csv(OUT_EQUITY_CSV, index=False)

    plt.figure()
    plt.plot(df["timestamp"], df["equity"])
    plt.xlabel("Time")
    plt.ylabel("Equity (wealth index)")
    plt.title("Equity Curve (simple backtest)")
    plt.tight_layout()
    plt.savefig(OUT_PLOT, dpi=150)
    plt.close()

    print("Backtest complete.")
    print(f"Rows: {len(df)}")
    print(f"Trades: {trades}")
    print(f"Total net PnL: {total_pnl:.4f}")
    print(f"Annualized Sharpe (approx): {sr:.3f}")
    print(f"Max drawdown (fraction of peak): {mdd:.3f}")
    print(f"Saved: {OUT_EQUITY_CSV}")
    print(f"Saved: {OUT_PLOT}")

if __name__ == "__main__":
    main()
