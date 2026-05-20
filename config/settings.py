"""
NovaCart Inventory Optimization – Project Configuration
"""
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW = BASE_DIR / "data" / "raw"
DATA_PROCESSED = BASE_DIR / "data" / "processed"
OUTPUTS_DIR = BASE_DIR / "outputs"
REPORTS_DIR = BASE_DIR / "reports"

for p in [DATA_PROCESSED, OUTPUTS_DIR, REPORTS_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# ── Raw file names ─────────────────────────────────────────────────────────────
SALES_FILE = DATA_RAW / "sales_fact.csv"
PRODUCTS_FILE = DATA_RAW / "products_master.csv"
SUPPLIERS_FILE = DATA_RAW / "suppliers_master.csv"
INVENTORY_FILE = DATA_RAW / "inventory_snapshot.csv"

# ── Inventory policy ──────────────────────────────────────────────────────────
SERVICE_LEVEL_TARGET = 0.96          # ≥ 96 % fill-rate
Z_SCORE = 1.75                       # z for 96 % service level
STOCKOUT_TARGET = 0.02               # ≤ 2 % stockout rate
EXCESS_REDUCTION_TARGET = 0.15       # ≥ 15 % inventory reduction

# ── Forecast settings ─────────────────────────────────────────────────────────
FORECAST_HORIZON_WEEKS = 4           # weeks to forecast ahead
TRAIN_CUTOFF_WEEKS = 4               # last N weeks held out for evaluation

# ── Classification thresholds ────────────────────────────────────────────────
# ABC: cumulative revenue share
ABC_A_THRESHOLD = 0.70
ABC_B_THRESHOLD = 0.90

# XYZ: Coefficient of Variation
XYZ_X_CV = 0.30                      # CV ≤ 0.30 → stable
XYZ_Y_CV = 0.60                      # 0.30 < CV ≤ 0.60 → variable

# ── Random seed ──────────────────────────────────────────────────────────────
RANDOM_SEED = 42
