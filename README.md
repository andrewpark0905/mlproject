# Electricity Price Forecasting with Machine Learning (XGBoost)

## What this project is
This project predicts hourly day-ahead electricity prices using machine learning, then runs a simple backtest to see whether the predictions could be useful for decision-making.

The main goal is to practice an end-to-end workflow:
download data, clean it, build features, train a model, evaluate accuracy, and run a basic simulation.

## What data is used
The dataset is from Open Power System Data (OPSD) and contains hourly time series for multiple European market zones.  
In this project, the target is the Germany/Luxembourg day-ahead price series:

DE_LU_price_day_ahead

The raw data is stored in:
data/raw/time_series_60min_singleindex.csv

## How the pipeline works
Step 1: make_dataset.py  
Reads the large raw CSV and creates a smaller clean table for modeling. It keeps the timestamp, one chosen price column (renamed to price), and any available related columns (like load, wind, solar), then sorts by time and drops rows with missing target values.

Output:
data/processed/model_table.csv (and optionally model_table.parquet)

Step 2: build_features.py  
Takes the cleaned model table and creates model inputs (features), such as:
- time features (hour, day of week, month, weekend)
- lagged prices (1 hour, 24 hours, 168 hours)
- rolling price statistics (24-hour mean and standard deviation)
- optional lagged fundamentals if included

Output:
data/processed/features.parquet

Step 3: train_baseline.py  
Builds a simple benchmark forecast using yesterday’s price at the same hour (price_lag_24). This is a strong baseline for electricity prices because daily patterns are common.

Outputs:
reports/baseline_predictions.csv  
reports/baseline_actual_vs_pred.png

Step 4: train_xgboost.py  
Trains an XGBoost regression model on the engineered features and evaluates on a time-based split (train on earlier dates, test on later dates). The trained model is saved for reuse.

Outputs:
models/xgb_price.joblib  
reports/xgb_predictions.csv  
reports/xgb_metrics.txt

Step 5: backtest.py  
Runs a simple long/short/flat simulation using model predictions and saves an equity curve plot. This is a simplified educational backtest, not a real trading system.

Outputs:
reports/equity_curve.csv  
reports/equity_curve.png

## Results (example run)
Baseline (yesterday same hour):
Test MAE: 9.0444  
Test RMSE: 14.6372

XGBoost model:
Test MAE: 2.3226  
Test RMSE: 4.4320

Backtest (toy simulation):
Max drawdown: -0.056  
A Sharpe value is printed, but it should be interpreted carefully because this is a simplified simulation and does not include real market constraints.

## How to run (Windows)
Open a terminal in the project root folder (the folder containing src and data).

Activate your virtual environment:
```powershell
.\.venv\Scripts\Activate.ps1
