"""
ABC / XYZ SKU Classification
  ABC → cumulative revenue contribution (A: top 70%, B: next 20%, C: tail 10%)
  XYZ → demand variability (Coefficient of Variation)
       X: CV ≤ 0.30 (stable)
       Y: 0.30 < CV ≤ 0.60 (variable)
       Z: CV > 0.60 (erratic / volatile)
"""
import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config.settings import DATA_PROCESSED, OUTPUTS_DIR, ABC_A_THRESHOLD, ABC_B_THRESHOLD, XYZ_X_CV, XYZ_Y_CV


def abc_classify(sales: pd.DataFrame) -> pd.DataFrame:
    """Classify SKUs by cumulative revenue (ABC)."""
    sku_revenue = (
        sales.groupby("sku_id")["gross_revenue"]
        .sum()
        .reset_index()
        .rename(columns={"gross_revenue": "total_revenue"})
        .sort_values("total_revenue", ascending=False)
        .reset_index(drop=True)
    )

    total = sku_revenue["total_revenue"].sum()
    sku_revenue["cumulative_pct"] = sku_revenue["total_revenue"].cumsum() / total

    sku_revenue["abc_class"] = "C"
    sku_revenue.loc[sku_revenue["cumulative_pct"] <= ABC_A_THRESHOLD, "abc_class"] = "A"
    sku_revenue.loc[
        (sku_revenue["cumulative_pct"] > ABC_A_THRESHOLD)
        & (sku_revenue["cumulative_pct"] <= ABC_B_THRESHOLD),
        "abc_class",
    ] = "B"

    return sku_revenue[["sku_id", "total_revenue", "cumulative_pct", "abc_class"]]


def xyz_classify(weekly: pd.DataFrame) -> pd.DataFrame:
    """Classify SKUs by demand variability (XYZ)."""
    stats = (
        weekly.groupby("sku_id")["weekly_units"]
        .agg(mean_demand="mean", std_demand="std")
        .reset_index()
    )
    stats["std_demand"] = stats["std_demand"].fillna(0)
    stats["cv"] = np.where(
        stats["mean_demand"] > 0,
        stats["std_demand"] / stats["mean_demand"],
        0,
    )

    stats["xyz_class"] = "Z"
    stats.loc[stats["cv"] <= XYZ_X_CV, "xyz_class"] = "X"
    stats.loc[(stats["cv"] > XYZ_X_CV) & (stats["cv"] <= XYZ_Y_CV), "xyz_class"] = "Y"

    return stats[["sku_id", "mean_demand", "std_demand", "cv", "xyz_class"]]


def combined_classification(abc: pd.DataFrame, xyz: pd.DataFrame) -> pd.DataFrame:
    merged = abc.merge(xyz, on="sku_id")
    merged["abc_xyz"] = merged["abc_class"] + merged["xyz_class"]

    # Replenishment strategy mapping
    strategy_map = {
        "AX": "Continuous Review – tight safety stock",
        "AY": "Continuous Review – moderate safety stock",
        "AZ": "Frequent review – high safety stock / dual sourcing",
        "BX": "Periodic Review – standard safety stock",
        "BY": "Periodic Review – elevated safety stock",
        "BZ": "Periodic Review – high safety stock",
        "CX": "Min-Max policy – low investment",
        "CY": "Min-Max policy – moderate buffer",
        "CZ": "On-demand / JIT – investigate demand drivers",
    }
    merged["replenishment_strategy"] = merged["abc_xyz"].map(strategy_map).fillna("Review")

    return merged


def run_classification():
    print("=" * 60)
    print("ABC / XYZ Classification")
    print("=" * 60)

    sales = pd.read_csv(DATA_PROCESSED / "sales_engineered.csv")
    weekly = pd.read_csv(DATA_PROCESSED / "weekly_features.csv")

    abc = abc_classify(sales)
    xyz = xyz_classify(weekly)
    combined = combined_classification(abc, xyz)

    combined.to_csv(OUTPUTS_DIR / "sku_classification.csv", index=False)

    print("\nABC distribution:")
    print(combined["abc_class"].value_counts().to_string())
    print("\nXYZ distribution:")
    print(combined["xyz_class"].value_counts().to_string())
    print("\nTop 10 SKUs (AX):")
    ax = combined[combined["abc_xyz"] == "AX"][["sku_id", "total_revenue", "cv", "replenishment_strategy"]]
    print(ax.head(10).to_string(index=False))
    print(f"\n✓ Classification saved → outputs/sku_classification.csv")

    return combined


if __name__ == "__main__":
    run_classification()
