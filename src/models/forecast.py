"""
SKU-Level Weekly Demand Forecasting
Models: LightGBM (primary) + XGBoost (challenger)
Evaluation: MAPE, RMSE, MAE per SKU and overall
"""
import pandas as pd
import numpy as np
import joblib
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config.settings import DATA_PROCESSED, OUTPUTS_DIR, TRAIN_CUTOFF_WEEKS, RANDOM_SEED, FORECAST_HORIZON_WEEKS

from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
import lightgbm as lgb
import xgboost as xgb


FEATURE_COLS = [
    "avg_selling_price", "avg_discount", "promo_days", "holiday_days",
    "festival_days", "avg_campaign", "avg_traffic", "avg_competitor_pressure",
    "avg_visibility", "avg_engagement", "avg_seasonal_boost",
    "avg_discount_strength", "avg_competitor_price_idx", "competitor_stockout_days",
    "avg_price_gap", "avg_gross_margin", "is_festival_week", "is_weekend_heavy",
    "avg_weather", "year", "month", "quarter", "week_of_year",
    "weekly_lag_1w", "weekly_lag_2w", "weekly_lag_4w",
    "weekly_rolling_4w_mean", "weekly_rolling_4w_std",
    "sku_encoded",
]

TARGET = "weekly_units"


def prepare_data(weekly: pd.DataFrame):
    weekly = weekly.copy().sort_values(["sku_id", "week_start"])

    le = LabelEncoder()
    weekly["sku_encoded"] = le.fit_transform(weekly["sku_id"])

    # Train / test split: last TRAIN_CUTOFF_WEEKS weeks per SKU
    cutoff = weekly["week_start"].max() - pd.Timedelta(weeks=TRAIN_CUTOFF_WEEKS)
    train = weekly[weekly["week_start"] <= cutoff].dropna(subset=FEATURE_COLS)
    test = weekly[weekly["week_start"] > cutoff].dropna(subset=FEATURE_COLS)

    return train, test, le


def mape(y_true, y_pred):
    mask = y_true > 0
    if mask.sum() == 0:
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def train_lgbm(X_train, y_train, X_test, y_test):
    tscv = TimeSeriesSplit(n_splits=3)
    base_model = lgb.LGBMRegressor(objective="regression_l1", random_state=RANDOM_SEED, n_jobs=-1, verbose=-1)
    
    param_dist = {
        "num_leaves": [31, 63, 127],
        "learning_rate": [0.01, 0.05, 0.1],
        "n_estimators": [200, 500],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
        "reg_alpha": [0.0, 0.1, 0.5],
        "reg_lambda": [0.0, 0.1, 0.5]
    }
    
    search = RandomizedSearchCV(
        base_model, param_distributions=param_dist, n_iter=5, 
        scoring="neg_mean_absolute_error", cv=tscv, random_state=RANDOM_SEED, n_jobs=-1
    )
    search.fit(X_train, y_train)
    
    best_model = search.best_estimator_
    best_model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(period=-1)]
    )
    return best_model


def train_xgb(X_train, y_train, X_test, y_test):
    tscv = TimeSeriesSplit(n_splits=3)
    base_model = xgb.XGBRegressor(objective="reg:absoluteerror", random_state=RANDOM_SEED, n_jobs=-1, verbosity=0)
    
    param_dist = {
        "max_depth": [3, 6, 9],
        "learning_rate": [0.01, 0.05, 0.1],
        "n_estimators": [200, 500],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
        "reg_alpha": [0.0, 0.1, 0.5],
        "reg_lambda": [0.0, 0.1, 0.5]
    }
    
    search = RandomizedSearchCV(
        base_model, param_distributions=param_dist, n_iter=5, 
        scoring="neg_mean_absolute_error", cv=tscv, random_state=RANDOM_SEED, n_jobs=-1
    )
    search.fit(X_train, y_train)
    
    best_model = search.best_estimator_
    best_model.fit(X_train, y_train)
    return best_model


def evaluate_models(test: pd.DataFrame, lgbm_preds, xgb_preds):
    results = {}
    y = test[TARGET].values

    for name, preds in [("LightGBM", lgbm_preds), ("XGBoost", xgb_preds)]:
        preds_clipped = np.clip(preds, 0, None)
        results[name] = {
            "MAE": mean_absolute_error(y, preds_clipped),
            "RMSE": np.sqrt(mean_squared_error(y, preds_clipped)),
            "MAPE": mape(pd.Series(y), pd.Series(preds_clipped)),
        }

    return results


def evaluate_per_sku(test: pd.DataFrame, preds, model_name="LightGBM"):
    test = test.copy()
    test["predicted"] = np.clip(preds, 0, None)
    test["abs_error"] = np.abs(test[TARGET] - test["predicted"])
    test["pct_error"] = np.where(test[TARGET] > 0,
                                  test["abs_error"] / test[TARGET], np.nan)
    sku_metrics = test.groupby("sku_id").agg(
        actual_total=(TARGET, "sum"),
        predicted_total=("predicted", "sum"),
        mae=("abs_error", "mean"),
        mape=("pct_error", lambda x: x.mean() * 100),
    ).reset_index()
    sku_metrics["model"] = model_name
    return sku_metrics


def build_forecast(model, weekly: pd.DataFrame, le, n_weeks=FORECAST_HORIZON_WEEKS):
    """Recursive multi-step forecast for each SKU."""
    weekly = weekly.copy().sort_values(["sku_id", "week_start"])
    weekly["week_start"] = pd.to_datetime(weekly["week_start"])
    known = set(le.classes_)
    weekly["sku_encoded"] = weekly["sku_id"].apply(
        lambda x: le.transform([x])[0] if x in known else 0
    )
    last_week = weekly["week_start"].max()
    forecasts = []

    for sku in weekly["sku_id"].unique():
        sku_df = weekly[weekly["sku_id"] == sku].copy()
        history = sku_df.copy()

        for step in range(1, n_weeks + 1):
            next_week = last_week + pd.Timedelta(weeks=step)
            last_row = history.iloc[-1].copy()

            # Update time features
            new_row = last_row.copy()
            new_row["week_start"] = next_week
            new_row["year"] = next_week.year
            new_row["month"] = next_week.month
            new_row["quarter"] = (next_week.month - 1) // 3 + 1
            new_row["week_of_year"] = next_week.isocalendar()[1]

            # Update lags
            new_row["weekly_lag_1w"] = history.iloc[-1][TARGET] if TARGET in history.columns else history.iloc[-1]["weekly_rolling_4w_mean"]
            new_row["weekly_lag_2w"] = history.iloc[-2][TARGET] if len(history) >= 2 else new_row["weekly_lag_1w"]
            new_row["weekly_lag_4w"] = history.iloc[-4][TARGET] if len(history) >= 4 else new_row["weekly_lag_1w"]
            new_row["weekly_rolling_4w_mean"] = history[TARGET].iloc[-4:].mean() if TARGET in history.columns else history["weekly_rolling_4w_mean"].iloc[-1]
            new_row["weekly_rolling_4w_std"] = history[TARGET].iloc[-4:].std() if TARGET in history.columns else history["weekly_rolling_4w_std"].iloc[-1]

            row_df = pd.DataFrame([new_row])
            X = row_df[FEATURE_COLS]
            pred = max(0, model.predict(X)[0])

            new_row[TARGET] = pred
            new_row["predicted"] = pred
            history = pd.concat([history, pd.DataFrame([new_row])], ignore_index=True)

            forecasts.append({
                "sku_id": sku,
                "forecast_week": next_week,
                "forecasted_units": round(pred),
            })

    return pd.DataFrame(forecasts)


def run_forecasting():
    print("=" * 60)
    print("Demand Forecasting Pipeline")
    print("=" * 60)

    weekly = pd.read_csv(DATA_PROCESSED / "weekly_features.csv", parse_dates=["week_start"])

    train, test, le = prepare_data(weekly)
    X_train = train[FEATURE_COLS]
    y_train = train[TARGET]
    X_test = test[FEATURE_COLS]
    y_test = test[TARGET]

    print(f"  Train: {len(train):,} rows  |  Test: {len(test):,} rows")

    print("\nTraining LightGBM …")
    lgbm_model = train_lgbm(X_train, y_train, X_test, y_test)
    lgbm_preds = lgbm_model.predict(X_test)

    print("Training XGBoost …")
    xgb_model = train_xgb(X_train, y_train, X_test, y_test)
    xgb_preds = xgb_model.predict(X_test)

    metrics = evaluate_models(test, lgbm_preds, xgb_preds)
    print("\n── Model Evaluation ──────────────────────────────────")
    for model_name, m in metrics.items():
        print(f"  {model_name:10s}  MAE={m['MAE']:.1f}  RMSE={m['RMSE']:.1f}  MAPE={m['MAPE']:.1f}%")

    # Choose best model by MAPE
    best_name = min(metrics, key=lambda k: metrics[k]["MAPE"])
    best_model = lgbm_model if best_name == "LightGBM" else xgb_model
    best_preds = lgbm_preds if best_name == "LightGBM" else xgb_preds
    print(f"\n  Best model: {best_name} (MAPE = {metrics[best_name]['MAPE']:.1f}%)")

    # Per-SKU metrics
    sku_metrics = evaluate_per_sku(test, best_preds, best_name)
    sku_metrics.to_csv(OUTPUTS_DIR / "sku_forecast_metrics.csv", index=False)

    # Feature importance
    if best_name == "LightGBM":
        imp = pd.DataFrame({
            "feature": FEATURE_COLS,
            "importance": lgbm_model.feature_importances_,
        }).sort_values("importance", ascending=False)
    else:
        imp = pd.DataFrame({
            "feature": FEATURE_COLS,
            "importance": xgb_model.feature_importances_,
        }).sort_values("importance", ascending=False)
    imp.to_csv(OUTPUTS_DIR / "feature_importance.csv", index=False)

    # 4-week forecast
    print(f"\nGenerating {FORECAST_HORIZON_WEEKS}-week forward forecast …")
    forecast_df = build_forecast(best_model, weekly, le)
    forecast_df.to_csv(OUTPUTS_DIR / "demand_forecast.csv", index=False)

    # Save model
    model_dir = OUTPUTS_DIR / "models"
    model_dir.mkdir(exist_ok=True)
    joblib.dump(best_model, model_dir / f"{best_name.lower()}_model.pkl")
    joblib.dump(le, model_dir / "label_encoder.pkl")
    print(f"✓ Model saved → outputs/models/")

    # Save eval metrics
    pd.DataFrame(metrics).T.reset_index(names="model").to_csv(
        OUTPUTS_DIR / "model_evaluation.csv", index=False
    )

    print("\n✓ Forecasting complete")
    return best_model, forecast_df, sku_metrics, metrics


if __name__ == "__main__":
    run_forecasting()
