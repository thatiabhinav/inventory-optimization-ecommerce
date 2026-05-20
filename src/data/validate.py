"""
Data Integrity Validation for NovaCart Datasets
Checks: primary/foreign keys, nulls, business rules, date ordering
"""
import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config.settings import *


# ─────────────────────────────────────────────────────────────────────────────
def load_raw():
    sales = pd.read_csv(SALES_FILE, parse_dates=["date"], dayfirst=False)
    products = pd.read_csv(PRODUCTS_FILE)
    suppliers = pd.read_csv(SUPPLIERS_FILE)
    inventory = pd.read_csv(INVENTORY_FILE)
    return sales, products, suppliers, inventory


def validate_primary_keys(products, suppliers, inventory, sales):
    issues = []

    # products: sku_id unique?
    dupes = products["sku_id"].duplicated().sum()
    if dupes:
        issues.append(f"products_master: {dupes} duplicate sku_id rows")

    # suppliers: supplier_id unique?
    dupes = suppliers["supplier_id"].duplicated().sum()
    if dupes:
        issues.append(f"suppliers_master: {dupes} duplicate supplier_id rows")

    # inventory: sku_id unique?
    dupes = inventory["sku_id"].duplicated().sum()
    if dupes:
        issues.append(f"inventory_snapshot: {dupes} duplicate sku_id rows")

    return issues


def validate_foreign_keys(products, suppliers, inventory, sales):
    issues = []

    valid_skus = set(products["sku_id"])
    valid_sups = set(suppliers["supplier_id"])

    # sales → products
    bad = sales[~sales["sku_id"].isin(valid_skus)]["sku_id"].nunique()
    if bad:
        issues.append(f"sales_fact: {bad} sku_ids not in products_master")

    # products → suppliers
    bad = products[~products["supplier_id"].isin(valid_sups)]["supplier_id"].nunique()
    if bad:
        issues.append(f"products_master: {bad} supplier_ids not in suppliers_master")

    # inventory → products
    bad = inventory[~inventory["sku_id"].isin(valid_skus)]["sku_id"].nunique()
    if bad:
        issues.append(f"inventory_snapshot: {bad} sku_ids not in products_master")

    # inventory → suppliers
    bad = inventory[~inventory["supplier_id"].isin(valid_sups)]["supplier_id"].nunique()
    if bad:
        issues.append(f"inventory_snapshot: {bad} supplier_ids not in suppliers_master")

    return issues


def validate_nulls(sales, products, suppliers, inventory):
    issues = []
    for name, df in [("sales_fact", sales), ("products_master", products),
                     ("suppliers_master", suppliers), ("inventory_snapshot", inventory)]:
        nulls = df.isnull().sum()
        nulls = nulls[nulls > 0]
        if not nulls.empty:
            issues.append(f"{name} nulls:\n{nulls.to_string()}")
    return issues


def validate_business_rules(sales, products, inventory, suppliers):
    issues = []

    # units_sold must be ≥ 0
    neg = (sales["units_sold"] < 0).sum()
    if neg:
        issues.append(f"sales_fact: {neg} rows with negative units_sold")

    # selling_price > 0
    bad = (sales["selling_price"] <= 0).sum()
    if bad:
        issues.append(f"sales_fact: {bad} rows with non-positive selling_price")

    # gross_revenue = units_sold × selling_price (allow ±1% tolerance)
    expected_rev = sales["units_sold"] * sales["selling_price"]
    mismatch = (~np.isclose(sales["gross_revenue"], expected_rev, rtol=0.01)).sum()
    if mismatch:
        issues.append(f"sales_fact: {mismatch} rows where gross_revenue ≠ units_sold × selling_price")

    # discount_pct range [0,1]
    bad = ((sales["discount_pct"] < 0) | (sales["discount_pct"] > 1)).sum()
    if bad:
        issues.append(f"sales_fact: {bad} rows with discount_pct outside [0,1]")

    # mrp > cost_price
    bad = (products["mrp"] <= products["cost_price"]).sum()
    if bad:
        issues.append(f"products_master: {bad} rows where mrp ≤ cost_price")

    # current_stock ≥ 0
    bad = (inventory["current_stock"] < 0).sum()
    if bad:
        issues.append(f"inventory_snapshot: {bad} rows with negative current_stock")

    # safety_stock < reorder_point
    bad = (inventory["safety_stock"] >= inventory["reorder_point"]).sum()
    if bad:
        issues.append(f"inventory_snapshot: {bad} rows where safety_stock ≥ reorder_point")

    # avg_lead_time > 0
    bad = (suppliers["avg_lead_time"] <= 0).sum()
    if bad:
        issues.append(f"suppliers_master: {bad} rows with non-positive avg_lead_time")

    return issues


def validate_dates(sales):
    issues = []
    if sales["date"].isnull().any():
        issues.append("sales_fact: null dates detected")
    duplicates = sales.groupby(["date", "sku_id"]).size()
    dupe_rows = (duplicates > 1).sum()
    if dupe_rows:
        issues.append(f"sales_fact: {dupe_rows} (date, sku_id) duplicate pairs")
    return issues


def fix_data(sales, products, suppliers, inventory):
    """Apply corrections where violations are found."""
    # Fix gross_revenue mismatches
    sales = sales.copy()
    bad_rev = ~np.isclose(sales["gross_revenue"], sales["units_sold"] * sales["selling_price"], rtol=0.01)
    if bad_rev.any():
        sales.loc[bad_rev, "gross_revenue"] = (
            sales.loc[bad_rev, "units_sold"] * sales.loc[bad_rev, "selling_price"]
        ).round(2)

    # Clip discount_pct to [0,1]
    sales["discount_pct"] = sales["discount_pct"].clip(0, 1)

    # Ensure non-negative units
    sales["units_sold"] = sales["units_sold"].clip(lower=0)

    # Handle Outliers using IQR for units_sold (Capping)
    Q1 = sales["units_sold"].quantile(0.25)
    Q3 = sales["units_sold"].quantile(0.75)
    IQR = Q3 - Q1
    upper_bound = Q3 + 1.5 * IQR
    sales["units_sold"] = np.where(sales["units_sold"] > upper_bound, upper_bound, sales["units_sold"])

    # Null imputation: Impute missing selling_price using median per SKU, fallback to global median
    if sales["selling_price"].isnull().any():
        sales["selling_price"] = sales.groupby("sku_id")["selling_price"].transform(lambda x: x.fillna(x.median()))
        sales["selling_price"] = sales["selling_price"].fillna(sales["selling_price"].median())

    # Sort sales chronologically
    sales = sales.sort_values(["sku_id", "date"]).reset_index(drop=True)

    return sales, products, suppliers, inventory


def run_validation():
    print("=" * 60)
    print("NovaCart Data Validation Report")
    print("=" * 60)

    sales, products, suppliers, inventory = load_raw()

    all_issues = []
    all_issues += validate_primary_keys(products, suppliers, inventory, sales)
    all_issues += validate_foreign_keys(products, suppliers, inventory, sales)
    all_issues += validate_nulls(sales, products, suppliers, inventory)
    all_issues += validate_business_rules(sales, products, inventory, suppliers)
    all_issues += validate_dates(sales)

    if all_issues:
        print(f"\n⚠  {len(all_issues)} issue(s) found:\n")
        for i, issue in enumerate(all_issues, 1):
            print(f"  {i}. {issue}")
    else:
        print("\n✓ All validation checks passed — no issues found.")

    print("\n── Applying fixes ──")
    sales, products, suppliers, inventory = fix_data(sales, products, suppliers, inventory)

    # Save cleaned data
    sales.to_csv(DATA_PROCESSED / "sales_fact_clean.csv", index=False)
    products.to_csv(DATA_PROCESSED / "products_master_clean.csv", index=False)
    suppliers.to_csv(DATA_PROCESSED / "suppliers_master_clean.csv", index=False)
    inventory.to_csv(DATA_PROCESSED / "inventory_snapshot_clean.csv", index=False)

    print("✓ Cleaned data saved to data/processed/")
    print(f"\nSales date range : {sales['date'].min().date()} → {sales['date'].max().date()}")
    print(f"SKUs in sales    : {sales['sku_id'].nunique()}")
    print(f"Total records    : {len(sales):,}")

    return sales, products, suppliers, inventory


if __name__ == "__main__":
    run_validation()
