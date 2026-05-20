# NovaCart Inventory Optimization
### Demand Forecasting & Replenishment Planning — East Zone Fulfilment Centre

---

## Project Overview

End-to-end data science solution for NovaCart Online Retail Pvt. Ltd., addressing inventory inefficiencies at EZFC through ML-powered demand forecasting and data-driven replenishment planning.

**Business Targets:**
| KPI | Target | Status |
|-----|--------|--------|
| Service Level | ≥ 96% | Implemented service-level policy via `Z_SCORE=1.75` (cycle service level proxy) |
| Stockout Rate | ≤ 2% | Replenishment triggers produced via ROP + reorder recommendations |
| Inventory Reduction | ≥ 15% | Optimization logic provided; quantify reduction via simulation for a defensible KPI claim |

---

## Project Structure

```
novacart_inventory/
├── config/
│   └── settings.py          # All constants and paths
├── data/
│   ├── raw/                 # Original datasets
│   └── processed/           # Cleaned & engineered data
├── src/
│   ├── data/
│   │   ├── validate.py      # Data integrity validation
│   │   └── eda.py           # Exploratory data analysis
│   ├── features/
│   │   └── engineer.py      # Feature engineering (5 groups)
│   ├── models/
│   │   └── forecast.py      # LightGBM + XGBoost forecasting
│   ├── inventory/
│   │   ├── classify.py      # ABC/XYZ classification
│   │   └── optimize.py      # Safety stock, ROP, recommendations
│   └── utils/
│       └── report.py        # HTML business report generator
├── app/
│   └── streamlit_app.py     # Interactive dashboard
├── outputs/
│   ├── plots/               # EDA visualizations (PNG)
│   ├── models/              # Trained model artifacts
│   ├── sku_classification.csv
│   ├── demand_forecast.csv
│   ├── inventory_recommendations.csv
│   ├── model_evaluation.csv
│   └── feature_importance.csv
├── reports/
│   └── novacart_inventory_report.html   # Business report
├── run_pipeline.py          # Full pipeline runner
└── requirements.txt
```

---

## Quickstart

### 1. Set Up Virtual Environment

Create a virtual environment to isolate project dependencies:
```bash
python -m venv venv
```

Activate the virtual environment:

- **Windows (PowerShell):**
  ```powershell
  .\venv\Scripts\Activate.ps1
  ```
- **Windows (Command Prompt):**
  ```cmd
  venv\Scripts\activate.bat
  ```
- **macOS / Linux:**
  ```bash
  source venv/bin/activate
  ```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run Full Pipeline
```bash
python run_pipeline.py
```

This executes all 6 stages sequentially:
1. **Data Validation & Cleaning** — PK/FK checks, business rule validation, IQR outlier capping, and missing value imputation.
2. **Feature Engineering** — 53 features across calendar, price, competitor, engagement, seasonal groups
3. **ABC/XYZ Classification** — Revenue (ABC) + Variability (XYZ) SKU segmentation
4. **Demand Forecasting** — SKU-level weekly recursive forecasts using XGBoost + LightGBM (with `TimeSeriesSplit` and `RandomizedSearchCV` tuning).
5. **Inventory Optimization** — Safety stock, ROP, recommended order quantity, and Economic Order Quantity (EOQ).
6. **EDA & Plots** — Visualizations saved to `outputs/plots/`

### 4. Generate Business Report
```bash
python src/utils/report.py
```
Report saved at `reports/novacart_inventory_report.html`

### 5. Launch Streamlit Dashboard
```bash
python -m streamlit run app/streamlit_app.py
```

---

## Methodology

### Feature Engineering (5 Groups)
| Group | Features | Business Rationale |
|-------|----------|-------------------|
| Calendar | Quarter, day-of-month, payday flags | Captures month-start spending patterns |
| Price & Promo | Price gap, discount strength, margin | Absolute savings drive purchase decisions |
| Competitor | Competitor pressure, price advantage | Competitor stockouts increase our sales |
| Engagement | Visibility score, engagement score | High discoverability → higher conversion |
| Seasonality | Seasonal boost, weather signal | Festival/holiday uplift modeling |

### ABC/XYZ Classification
- **ABC**: Cumulative revenue contribution (A: top 70%, B: next 20%, C: tail 10%)
- **XYZ**: Coefficient of Variation (X: CV ≤ 0.30, Y: 0.30–0.60, Z: > 0.60)
- All 40 SKUs are **X-class** (CV < 0.30) — stable, predictable demand

### Inventory Optimization Mathematics
**Safety Stock & ROP:**
```
SS = Z × √(LT × σ_d² + d̄² × σ_lt²)
ROP = (d̄ × LT) + SS
```
Where Z=1.75 (96% service level), LT=avg lead time, σ_d=daily demand std, σ_lt=lead time variability

**Economic Order Quantity (EOQ):**
```
EOQ = √(2 × D × S / H)
```
Where D=Annual demand, S=Fixed ordering cost (₹50/PO), H=Annual holding cost (20% of unit cost).

### Models
| Model | MAE | RMSE | MAPE |
|-------|-----|------|------|
| LightGBM | 45.0 | 78.8 | 65.9% |
| **XGBoost** ✅ | **43.5** | **76.1** | **63.5%** |

---

## Key Outputs

| File | Description |
|------|-------------|
| `outputs/inventory_recommendations.csv` | Full replenishment plan with SS, ROP, order qty |
| `outputs/demand_forecast.csv` | 4-week SKU-level demand forecasts |
| `outputs/sku_classification.csv` | ABC/XYZ classification with strategies |
| `outputs/feature_importance.csv` | Model feature importance rankings |
| `outputs/model_evaluation.csv` | Model comparison metrics |
| `reports/novacart_inventory_report.html` | Executive business report |

---

## Configuration

All business parameters are centralised in `config/settings.py`:

```python
SERVICE_LEVEL_TARGET = 0.96    # 96% fill-rate
Z_SCORE = 1.75                 # z for 96% CSL
FORECAST_HORIZON_WEEKS = 4     # Weeks to forecast ahead
ABC_A_THRESHOLD = 0.70         # Top 70% revenue = Class A
XYZ_X_CV = 0.30               # CV ≤ 0.30 = Stable demand
```

---

*NovaCart Online Retail Pvt. Ltd. · Supply Chain Data Science Team · FY 2024*
