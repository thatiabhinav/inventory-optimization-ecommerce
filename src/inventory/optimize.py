"""
Inventory Optimization Module
Calculates:
  - Safety Stock (demand & lead time uncertainty)
  - Reorder Point (ROP)
  - Recommended Order Quantity
  - Generates actionable replenishment recommendations
"""
import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config.settings import DATA_PROCESSED, OUTPUTS_DIR, Z_SCORE, FORECAST_HORIZON_WEEKS


def compute_safety_stock(
    mean_demand_daily: float,
    std_demand_daily: float,
    avg_lead_time: float,
    lead_time_variability: float,
    z: float = Z_SCORE,
) -> float:
    """
    Safety Stock = Z × √( LT × σ_d² + d̄² × σ_lt² )
    Where:
        LT  = average lead time (days)
        σ_d = daily demand std dev
        d̄   = mean daily demand
        σ_lt = lead time std dev
    """
    demand_component = avg_lead_time * (std_demand_daily ** 2)
    lead_time_component = (mean_demand_daily ** 2) * (lead_time_variability ** 2)
    safety_stock = z * np.sqrt(demand_component + lead_time_component)
    return max(0.0, round(safety_stock, 1))


def compute_rop(
    mean_demand_daily: float,
    avg_lead_time: float,
    safety_stock: float,
) -> float:
    """ROP = (Average Daily Demand × Lead Time) + Safety Stock"""
    return max(0.0, round(mean_demand_daily * avg_lead_time + safety_stock, 1))


def compute_order_quantity(
    forecasted_weekly_units: float,
    current_stock: float,
    inbound_qty: float,
    rop: float,
    weeks: int = FORECAST_HORIZON_WEEKS,
) -> float:
    """
    Order Qty = max(0, Forecast Demand for horizon - (Current Stock + Inbound - ROP buffer))
    Ensures we cover forecast demand + maintain ROP buffer
    """
    total_available = current_stock + inbound_qty
    forecast_need = forecasted_weekly_units * weeks
    needed = forecast_need + rop - total_available
    return max(0.0, round(needed, 0))


def compute_eoq(annual_demand: float, ordering_cost: float, holding_cost_per_unit: float) -> float:
    """
    Economic Order Quantity (EOQ) = sqrt(2 * D * S / H)
    Where:
        D = Annual demand
        S = Ordering cost per order
        H = Holding cost per unit per year
    """
    if holding_cost_per_unit <= 0 or annual_demand <= 0:
        return 0.0
    eoq = np.sqrt((2 * annual_demand * ordering_cost) / holding_cost_per_unit)
    return round(eoq, 0)



def build_inventory_recommendations(
    classification: pd.DataFrame,
    inventory: pd.DataFrame,
    suppliers: pd.DataFrame,
    forecast: pd.DataFrame,
    sales: pd.DataFrame,
    products: pd.DataFrame,
) -> pd.DataFrame:

    # Compute daily demand stats per SKU
    daily_stats = (
        sales.groupby("sku_id")["units_sold"]
        .agg(mean_daily_demand="mean", std_daily_demand="std")
        .reset_index()
    )
    daily_stats["std_daily_demand"] = daily_stats["std_daily_demand"].fillna(0)

    # Aggregate forecast (next 4 weeks)
    forecast_agg = (
        forecast.groupby("sku_id")["forecasted_units"]
        .sum()
        .reset_index()
        .rename(columns={"forecasted_units": "forecasted_4w_units"})
    )
    forecast_weekly_avg = (
        forecast.groupby("sku_id")["forecasted_units"]
        .mean()
        .reset_index()
        .rename(columns={"forecasted_units": "avg_weekly_forecast"})
    )

    # Merge all data
    df = (
        inventory
        .merge(suppliers[["supplier_id", "avg_lead_time", "lead_time_variability"]], on="supplier_id", how="left")
        .merge(daily_stats, on="sku_id", how="left")
        .merge(forecast_agg, on="sku_id", how="left")
        .merge(forecast_weekly_avg, on="sku_id", how="left")
        .merge(classification[["sku_id", "abc_class", "xyz_class", "abc_xyz",
                                "replenishment_strategy", "total_revenue", "cv"]], on="sku_id", how="left")
        .merge(products[["sku_id", "sku_name", "category", "sub_category", "mrp", "cost_price"]], on="sku_id", how="left")
    )

    df["avg_lead_time"] = df["avg_lead_time"].fillna(df["lead_time_days"])
    df["lead_time_variability"] = df["lead_time_variability"].fillna(2)
    df["mean_daily_demand"] = df["mean_daily_demand"].fillna(0)
    df["std_daily_demand"] = df["std_daily_demand"].fillna(0)
    df["avg_weekly_forecast"] = df["avg_weekly_forecast"].fillna(df["mean_daily_demand"] * 7)

    # Calculate safety stock
    df["recommended_safety_stock"] = df.apply(
        lambda r: compute_safety_stock(
            r["mean_daily_demand"],
            r["std_daily_demand"],
            r["avg_lead_time"],
            r["lead_time_variability"],
        ), axis=1
    )

    # Calculate ROP
    df["recommended_rop"] = df.apply(
        lambda r: compute_rop(r["mean_daily_demand"], r["avg_lead_time"], r["recommended_safety_stock"]),
        axis=1,
    )

    # Calculate recommended order quantity
    df["recommended_order_qty"] = df.apply(
        lambda r: compute_order_quantity(
            r["avg_weekly_forecast"],
            r["current_stock"],
            r["inbound_shipment_qty"],
            r["recommended_rop"],
        ), axis=1,
    )

    # Calculate EOQ
    ORDERING_COST = 50.0 # Assumed fixed ordering cost per PO
    HOLDING_COST_PCT = 0.20 # Assumed 20% annual holding cost
    
    df["annual_demand"] = df["mean_daily_demand"] * 365
    df["holding_cost"] = df["cost_price"] * HOLDING_COST_PCT
    
    df["recommended_eoq"] = df.apply(
        lambda r: compute_eoq(
            r["annual_demand"],
            ORDERING_COST,
            r["holding_cost"]
        ), axis=1
    )

    # Stockout risk flag
    df["days_of_cover"] = np.where(
        df["mean_daily_demand"] > 0,
        df["current_stock"] / df["mean_daily_demand"],
        999,
    )
    df["stockout_risk"] = df["days_of_cover"] < df["avg_lead_time"]
    df["stockout_risk_label"] = df["stockout_risk"].map({True: "HIGH", False: "LOW"})

    # Overstock flag: current_stock > 2× 4-week forecast
    df["overstock_flag"] = df["current_stock"] > (df["avg_weekly_forecast"] * 8)  # 8 weeks cover
    df["overstock_label"] = df["overstock_flag"].map({True: "OVERSTOCKED", False: "OK"})

    # Urgent action flag
    df["action_required"] = (
        (df["recommended_order_qty"] > 0) & (df["current_stock"] <= df["recommended_rop"])
    )

    # Inventory value
    df["inventory_value"] = df["current_stock"] * df["cost_price"]

    # Priority score: higher for high-revenue, high-risk SKUs
    df["priority_score"] = (
        (df["abc_class"].map({"A": 3, "B": 2, "C": 1}).fillna(1)) * 2
        + (df["xyz_class"].map({"Z": 3, "Y": 2, "X": 1}).fillna(1))
        + (df["stockout_risk"].astype(int) * 3)
    )

    df = df.sort_values("priority_score", ascending=False).reset_index(drop=True)

    return df


def generate_volatile_sku_report(classification: pd.DataFrame, weekly: pd.DataFrame) -> pd.DataFrame:
    """Identify and characterise volatile SKUs (AZ and high CV)."""
    volatile = classification[classification["xyz_class"] == "Z"].copy()
    volatile = volatile.sort_values("cv", ascending=False)

    # Add weekly demand stats for context
    weekly_stats = weekly.groupby("sku_id")["weekly_units"].agg(
        min_weekly="min",
        max_weekly="max",
        median_weekly="median",
        weeks_zero=lambda x: (x == 0).sum(),
    ).reset_index()

    volatile = volatile.merge(weekly_stats, on="sku_id", how="left")
    volatile["demand_range"] = volatile["max_weekly"] - volatile["min_weekly"]

    return volatile


def run_optimization():
    print("=" * 60)
    print("Inventory Optimization & Recommendations")
    print("=" * 60)

    classification = pd.read_csv(OUTPUTS_DIR / "sku_classification.csv")
    inventory = pd.read_csv(DATA_PROCESSED / "inventory_snapshot_clean.csv")
    suppliers = pd.read_csv(DATA_PROCESSED / "suppliers_master_clean.csv")
    forecast = pd.read_csv(OUTPUTS_DIR / "demand_forecast.csv", parse_dates=["forecast_week"])
    sales = pd.read_csv(DATA_PROCESSED / "sales_engineered.csv")
    products = pd.read_csv(DATA_PROCESSED / "products_master_clean.csv")
    weekly = pd.read_csv(DATA_PROCESSED / "weekly_features.csv")

    recs = build_inventory_recommendations(
        classification, inventory, suppliers, forecast, sales, products
    )
    recs.to_csv(OUTPUTS_DIR / "inventory_recommendations.csv", index=False)

    volatile = generate_volatile_sku_report(classification, weekly)
    volatile.to_csv(OUTPUTS_DIR / "volatile_skus.csv", index=False)

    # Summary stats
    n_stockout_risk = recs["stockout_risk"].sum()
    n_overstock = recs["overstock_flag"].sum()
    n_action = recs["action_required"].sum()
    total_inv_value = recs["inventory_value"].sum()
    total_order_value = (recs["recommended_order_qty"] * recs["cost_price"]).sum()

    print(f"\n  SKUs at stockout risk  : {n_stockout_risk}")
    print(f"  Overstocked SKUs       : {n_overstock}")
    print(f"  SKUs requiring reorder : {n_action}")
    print(f"  Current inventory value: ₹{total_inv_value:,.0f}")
    print(f"  Recommended order value: ₹{total_order_value:,.0f}")
    print(f"\n  Volatile (Z-class) SKUs: {len(volatile)}")
    print(f"\n✓ Recommendations saved → outputs/inventory_recommendations.csv")

    return recs, volatile


if __name__ == "__main__":
    run_optimization()
