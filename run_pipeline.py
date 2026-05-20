"""
NovaCart Inventory Optimization – Full Pipeline Runner
Executes all stages in sequence:
  1. Data Validation
  2. Feature Engineering
  3. ABC/XYZ Classification
  4. Demand Forecasting
  5. Inventory Optimization
  6. EDA & Reporting
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data.validate import run_validation
from src.features.engineer import run_feature_engineering
from src.inventory.classify import run_classification
from src.models.forecast import run_forecasting
from src.inventory.optimize import run_optimization
from src.data.eda import run_eda


def run_pipeline():
    start = time.time()
    print("\n" + "=" * 60)
    print("  NovaCart Inventory Optimization Pipeline")
    print("=" * 60)

    stages = [
        ("Stage 1 - Data Validation", run_validation),
        ("Stage 2 - Feature Engineering", run_feature_engineering),
        ("Stage 3 - ABC/XYZ Classification", run_classification),
        ("Stage 4 - Demand Forecasting", run_forecasting),
        ("Stage 5 - Inventory Optimization", run_optimization),
        ("Stage 6 - Exploratory Data Analysis", run_eda),
    ]

    results = {}
    for stage_name, fn in stages:
        print(f"\n{'-'*60}")
        print(f"  {stage_name}")
        print(f"{'-'*60}")
        t0 = time.time()
        try:
            result = fn()
            results[stage_name] = result
            print(f"  [OK] Completed in {time.time()-t0:.1f}s")
        except Exception as e:
            print(f"  [FAILED]: {e}")
            import traceback
            traceback.print_exc()

    elapsed = time.time() - start
    print(f"\n{'='*60}")
    print(f"  Pipeline complete  --  {elapsed:.1f}s total")
    print(f"{'='*60}")
    print("\nOutputs saved in outputs/:")
    for f in sorted(Path("outputs").rglob("*")):
        if f.is_file():
            print(f"  {f}")
    return results


if __name__ == "__main__":
    run_pipeline()
