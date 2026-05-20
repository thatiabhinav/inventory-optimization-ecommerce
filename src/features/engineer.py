"""
Feature Engineering for NovaCart Demand Forecasting
Implements all 5 feature groups from the project brief:
  1. Calendar-driven features
  2. Price & promotion features
  3. Competitive environment features
  4. Discoverability & engagement features
  5. Seasonal influence features
"""
import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config.settings import DATA_PROCESSED


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["quarter"] = df["date"].dt.quarter
    df["day_of_month"] = df["date"].dt.day
    df["year"] = df["date"].dt.year

    # early-month payday signal (days 1–5 and 28–31)
    df["early_month"] = df["day_of_month"].le(5).astype(int)
    df["end_month"] = df["day_of_month"].ge(28).astype(int)

    # month-start / month-end aggregate flags
    df["is_month_start"] = df["date"].dt.is_month_start.astype(int)
    df["is_month_end"] = df["date"].dt.is_month_end.astype(int)

    return df


def add_price_promotion_features(df: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Merge MRP
    df = df.merge(products[["sku_id", "mrp", "cost_price"]], on="sku_id", how="left")

    # Price gap: absolute savings for the customer
    df["price_gap"] = (df["mrp"] - df["selling_price"]).clip(lower=0)

    # Discount strength: combined discount × campaign intensity
    df["discount_strength"] = df["discount_pct"] * (1 + df["campaign_intensity"])

    # Margin: (selling_price - cost_price) / selling_price
    df["gross_margin"] = ((df["selling_price"] - df["cost_price"]) / df["selling_price"]).clip(-1, 1)

    # Effective promo signal
    df["effective_promo"] = (df["promo_flag"] * (1 + df["discount_strength"])).astype(float)

    return df


def add_competitor_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Competitor pressure: lower comp price + comp stockout both increase our sales
    df["competitor_pressure"] = (
        (2 - df["competitor_price_index"]) + df["competitor_stockout_flag"]
    )
    # Price advantage: how much cheaper we are vs competitor
    df["price_advantage"] = 1 - df["competitor_price_index"]
    return df


def add_engagement_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Visibility score: stock_visibility + inverse rank
    max_rank = df["product_visibility_rank"].max()
    df["rank_score"] = 1 - (df["product_visibility_rank"] / max_rank)
    df["visibility_score"] = (df["stock_visibility_score"] + df["rank_score"]) / 2

    # Engagement score: rating × log(review_volume + 1)
    df["engagement_score"] = df["rating_score"] * np.log1p(df["review_volume"])

    # Combined discoverability
    df["discoverability"] = df["visibility_score"] * df["traffic_index"]

    return df


def add_seasonal_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    season_map = {"winter": 1, "summer": 1, "other": 0}
    df["is_peak_season"] = df["season_tag"].map(season_map).fillna(0).astype(int)

    # Seasonal demand boost: festival + holiday + peak season interaction
    df["seasonal_boost"] = (
        df["is_festival_month"] * 1.5
        + df["holiday_flag"] * 1.2
        + df["is_peak_season"] * 0.8
    )

    # Weather-season interaction for sensitive categories
    df["weather_season_signal"] = df["weather_index"] * df["is_peak_season"]

    return df


def add_lag_features(df: pd.DataFrame, lags=(7, 14, 21)) -> pd.DataFrame:
    """Per-SKU lag features on units_sold."""
    df = df.sort_values(["sku_id", "date"]).copy()
    for lag in lags:
        df[f"units_lag_{lag}d"] = (
            df.groupby("sku_id")["units_sold"].shift(lag)
        )
    # Rolling 7-day mean
    df["rolling_7d_mean"] = (
        df.groupby("sku_id")["units_sold"]
        .transform(lambda x: x.shift(1).rolling(7, min_periods=1).mean())
    )
    # Rolling 14-day std (demand volatility)
    df["rolling_14d_std"] = (
        df.groupby("sku_id")["units_sold"]
        .transform(lambda x: x.shift(1).rolling(14, min_periods=2).std().fillna(0))
    )
    return df


def build_weekly_features(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily data to weekly level for forecasting."""
    df = df.copy()
    df["week_start"] = df["date"] - pd.to_timedelta(df["date"].dt.dayofweek, unit="D")

    weekly = df.groupby(["sku_id", "week_start"]).agg(
        weekly_units=("units_sold", "sum"),
        avg_selling_price=("selling_price", "mean"),
        avg_discount=("discount_pct", "mean"),
        promo_days=("promo_flag", "sum"),
        holiday_days=("holiday_flag", "sum"),
        festival_days=("is_festival_month", "sum"),
        avg_campaign=("campaign_intensity", "mean"),
        avg_traffic=("traffic_index", "mean"),
        avg_competitor_pressure=("competitor_pressure", "mean"),
        avg_visibility=("visibility_score", "mean"),
        avg_engagement=("engagement_score", "mean"),
        avg_seasonal_boost=("seasonal_boost", "mean"),
        avg_discount_strength=("discount_strength", "mean"),
        avg_competitor_price_idx=("competitor_price_index", "mean"),
        competitor_stockout_days=("competitor_stockout_flag", "sum"),
        avg_price_gap=("price_gap", "mean"),
        avg_gross_margin=("gross_margin", "mean"),
        is_festival_week=("is_festival_month", "max"),
        is_weekend_heavy=("is_weekend", "mean"),
        avg_weather=("weather_index", "mean"),
    ).reset_index()

    weekly["year"] = weekly["week_start"].dt.year
    weekly["month"] = weekly["week_start"].dt.month
    weekly["quarter"] = weekly["week_start"].dt.quarter
    weekly["week_of_year"] = weekly["week_start"].dt.isocalendar().week.astype(int)

    # SKU-level lag features on weekly demand
    weekly = weekly.sort_values(["sku_id", "week_start"])
    for lag in [1, 2, 4]:
        weekly[f"weekly_lag_{lag}w"] = (
            weekly.groupby("sku_id")["weekly_units"].shift(lag)
        )
    weekly["weekly_rolling_4w_mean"] = (
        weekly.groupby("sku_id")["weekly_units"]
        .transform(lambda x: x.shift(1).rolling(4, min_periods=1).mean())
    )
    weekly["weekly_rolling_4w_std"] = (
        weekly.groupby("sku_id")["weekly_units"]
        .transform(lambda x: x.shift(1).rolling(4, min_periods=2).std().fillna(0))
    )

    return weekly


def run_feature_engineering():
    print("=" * 60)
    print("Feature Engineering Pipeline")
    print("=" * 60)

    sales = pd.read_csv(DATA_PROCESSED / "sales_fact_clean.csv", parse_dates=["date"])
    products = pd.read_csv(DATA_PROCESSED / "products_master_clean.csv")

    print("Applying calendar features …")
    sales = add_calendar_features(sales)
    print("Applying price/promo features …")
    sales = add_price_promotion_features(sales, products)
    print("Applying competitor features …")
    sales = add_competitor_features(sales)
    print("Applying engagement features …")
    sales = add_engagement_features(sales)
    print("Applying seasonal features …")
    sales = add_seasonal_features(sales)
    print("Applying lag features …")
    sales = add_lag_features(sales)

    sales.to_csv(DATA_PROCESSED / "sales_engineered.csv", index=False)
    print(f"✓ Engineered daily features saved  →  {len(sales.columns)} columns, {len(sales):,} rows")

    print("\nBuilding weekly aggregates …")
    weekly = build_weekly_features(sales)
    weekly.to_csv(DATA_PROCESSED / "weekly_features.csv", index=False)
    print(f"✓ Weekly features saved  →  {len(weekly.columns)} columns, {len(weekly):,} rows")

    return sales, weekly


if __name__ == "__main__":
    run_feature_engineering()
