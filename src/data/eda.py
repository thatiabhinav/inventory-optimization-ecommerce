"""
Exploratory Data Analysis for NovaCart
Generates summary statistics and saves key plots.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config.settings import DATA_PROCESSED, OUTPUTS_DIR

PLOT_DIR = OUTPUTS_DIR / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

PALETTE = "#1a56db"
sns.set_theme(style="whitegrid", palette="muted")


def _save(fig, name):
    fig.savefig(PLOT_DIR / f"{name}.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_weekly_demand_trend(weekly: pd.DataFrame):
    weekly["week_start"] = pd.to_datetime(weekly["week_start"])
    agg = weekly.groupby("week_start")["weekly_units"].sum().reset_index()
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(agg["week_start"], agg["weekly_units"], color=PALETTE, linewidth=1.8)
    ax.set(title="Total Weekly Units Sold – All SKUs", xlabel="Week", ylabel="Units")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    _save(fig, "weekly_demand_trend")


def plot_category_revenue(sales: pd.DataFrame, products: pd.DataFrame):
    merged = sales.merge(products[["sku_id", "category"]], on="sku_id", how="left")
    cat_rev = merged.groupby("category")["gross_revenue"].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(x=cat_rev.values / 1e6, y=cat_rev.index, ax=ax, color=PALETTE)
    ax.set(title="Gross Revenue by Category (₹ Million)", xlabel="Revenue (₹M)", ylabel="")
    _save(fig, "category_revenue")


def plot_promo_uplift(sales: pd.DataFrame):
    avg = sales.groupby("promo_flag")["units_sold"].mean()
    fig, ax = plt.subplots(figsize=(6, 4))
    avg.plot(kind="bar", ax=ax, color=["#6c757d", PALETTE], width=0.5)
    ax.set(title="Avg Daily Units Sold: Promo vs Non-Promo", xlabel="Promo Flag", ylabel="Avg Units")
    ax.set_xticklabels(["No Promo", "Promo"], rotation=0)
    _save(fig, "promo_uplift")


def plot_top_skus(sales: pd.DataFrame, n=15):
    top = sales.groupby("sku_id")["gross_revenue"].sum().nlargest(n).sort_values()
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top.index, top.values / 1e6, color=PALETTE)
    ax.set(title=f"Top {n} SKUs by Revenue (₹M)", xlabel="Revenue (₹M)")
    _save(fig, "top_skus_revenue")


def plot_abc_pie(classification: pd.DataFrame):
    counts = classification["abc_class"].value_counts()
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.pie(counts, labels=counts.index, autopct="%1.0f%%",
           colors=["#1a56db", "#76a9fa", "#bfdbfe"], startangle=90)
    ax.set_title("ABC Classification Distribution")
    _save(fig, "abc_distribution")


def plot_xyz_cv_distribution(classification: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 4))
    for cls, color in [("X", "#1a56db"), ("Y", "#f59e0b"), ("Z", "#ef4444")]:
        subset = classification[classification["xyz_class"] == cls]["cv"]
        ax.hist(subset, bins=15, alpha=0.7, label=f"Class {cls}", color=color)
    ax.set(title="CV Distribution by XYZ Class", xlabel="Coefficient of Variation", ylabel="SKU Count")
    ax.legend()
    _save(fig, "xyz_cv_distribution")


def plot_seasonal_demand(sales: pd.DataFrame):
    monthly = sales.groupby("month")["units_sold"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(monthly["month"], monthly["units_sold"], color=PALETTE)
    ax.set(title="Average Daily Units Sold by Month", xlabel="Month", ylabel="Avg Units")
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun",
                        "Jul","Aug","Sep","Oct","Nov","Dec"])
    _save(fig, "seasonal_demand_by_month")


def plot_stockout_risk(recs: pd.DataFrame):
    risk_counts = recs.groupby(["abc_class", "stockout_risk_label"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 4))
    risk_counts.plot(kind="bar", ax=ax, color=["#1a56db", "#ef4444"], width=0.6)
    ax.set(title="Stockout Risk by ABC Class", xlabel="ABC Class", ylabel="SKU Count")
    ax.legend(title="Risk")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    _save(fig, "stockout_risk_by_abc")


def run_eda():
    print("=" * 60)
    print("Exploratory Data Analysis")
    print("=" * 60)

    sales = pd.read_csv(DATA_PROCESSED / "sales_engineered.csv", parse_dates=["date"])
    products = pd.read_csv(DATA_PROCESSED / "products_master_clean.csv")
    weekly = pd.read_csv(DATA_PROCESSED / "weekly_features.csv")
    classification = pd.read_csv(OUTPUTS_DIR / "sku_classification.csv")
    recs = pd.read_csv(OUTPUTS_DIR / "inventory_recommendations.csv")

    print("  Generating plots …")
    plot_weekly_demand_trend(weekly)
    plot_category_revenue(sales, products)
    plot_promo_uplift(sales)
    plot_top_skus(sales)
    plot_abc_pie(classification)
    plot_xyz_cv_distribution(classification)
    plot_seasonal_demand(sales)
    plot_stockout_risk(recs)

    print(f"✓ Plots saved → outputs/plots/  ({len(list(PLOT_DIR.glob('*.png')))} files)")

    # Key stats summary
    print("\n── Key Dataset Statistics ───────────────────────────────")
    print(f"  Date range       : {sales['date'].min().date()} → {sales['date'].max().date()}")
    print(f"  Total SKUs       : {sales['sku_id'].nunique()}")
    print(f"  Total sales rows : {len(sales):,}")
    print(f"  Total revenue    : ₹{sales['gross_revenue'].sum():,.0f}")
    print(f"  Avg daily demand : {sales['units_sold'].mean():.1f} units/SKU/day")
    print(f"  Promo uplift     : {sales.groupby('promo_flag')['units_sold'].mean().pct_change().iloc[-1]*100:.1f}%")


if __name__ == "__main__":
    run_eda()
