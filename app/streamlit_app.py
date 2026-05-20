"""
NovaCart Inventory Optimization Dashboard
Interactive Streamlit App
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config.settings import OUTPUTS_DIR, DATA_PROCESSED

st.set_page_config(
    page_title="NovaCart Inventory Optimizer",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #1a56db15, #1a56db05);
        border: 1px solid #1a56db30;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #1a56db; }
    .metric-label { font-size: 0.85rem; color: #6b7280; margin-top: 4px; }
    .alert-high { background: #fef2f2; border-left: 4px solid #ef4444; padding: 8px 12px; border-radius: 4px; }
    .alert-ok { background: #f0fdf4; border-left: 4px solid #22c55e; padding: 8px 12px; border-radius: 4px; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    recs = pd.read_csv(OUTPUTS_DIR / "inventory_recommendations.csv")
    classification = pd.read_csv(OUTPUTS_DIR / "sku_classification.csv")
    forecast = pd.read_csv(OUTPUTS_DIR / "demand_forecast.csv", parse_dates=["forecast_week"])
    metrics = pd.read_csv(OUTPUTS_DIR / "sku_forecast_metrics.csv")
    importance = pd.read_csv(OUTPUTS_DIR / "feature_importance.csv")
    weekly = pd.read_csv(DATA_PROCESSED / "weekly_features.csv", parse_dates=["week_start"])
    sales = pd.read_csv(DATA_PROCESSED / "sales_engineered.csv", parse_dates=["date"])
    products = pd.read_csv(DATA_PROCESSED / "products_master_clean.csv")
    model_eval = pd.read_csv(OUTPUTS_DIR / "model_evaluation.csv")
    return recs, classification, forecast, metrics, importance, weekly, sales, products, model_eval


def kpi_card(col, value, label, delta=None, delta_color="normal"):
    with col:
        st.metric(label=label, value=value, delta=delta, delta_color=delta_color)


# ── Load ──────────────────────────────────────────────────────────────────────
recs, classification, forecast, metrics, importance, weekly, sales, products, model_eval = load_data()

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.image("https://via.placeholder.com/200x60?text=NovaCart", width=160)
st.sidebar.title("Filters")

page = st.sidebar.radio(
    "Navigation",
    ["📊 Executive Dashboard", "🔮 Demand Forecast", "📦 Inventory Recommendations",
     "🏷️ ABC/XYZ Classification", "🤖 Model Performance"],
)

selected_categories = st.sidebar.multiselect(
    "Category Filter",
    options=products["category"].unique().tolist(),
    default=products["category"].unique().tolist(),
)

# Filter recs by selected categories (recs already contains 'category' from the pipeline)
filtered = recs[recs["category"].isin(selected_categories)]

# ═══════════════════════════════════════════════════════════════
# PAGE 1 – Executive Dashboard
# ═══════════════════════════════════════════════════════════════
if page == "📊 Executive Dashboard":
    st.title("📦 NovaCart – Inventory Optimization Dashboard")
    st.caption("East Zone Fulfilment Centre (EZFC) · FY 2024")

    # KPIs
    col1, col2, col3, col4, col5 = st.columns(5)
    kpi_card(col1, f"₹{sales['gross_revenue'].sum()/1e7:.1f} Cr", "Total Revenue FY24")
    kpi_card(col2, f"{sales['sku_id'].nunique()}", "Active SKUs")
    kpi_card(col3, f"₹{filtered['inventory_value'].sum()/1e5:.1f}L", "Inventory Value")
    kpi_card(col4, f"{filtered['action_required'].sum()}", "Reorder Alerts", delta="Immediate action")
    kpi_card(col5, f"{filtered['stockout_risk'].sum()}", "Stockout Risk SKUs")

    st.divider()

    col_a, col_b = st.columns(2)

    with col_a:
        # Weekly demand trend
        weekly_total = weekly.groupby("week_start")["weekly_units"].sum().reset_index()
        fig = px.area(weekly_total, x="week_start", y="weekly_units",
                      title="Weekly Units Sold (All SKUs)",
                      labels={"week_start": "Week", "weekly_units": "Units Sold"},
                      color_discrete_sequence=["#1a56db"])
        fig.update_layout(showlegend=False, height=300)
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        # Category revenue pie
        cat_rev = sales.merge(products[["sku_id", "category"]], on="sku_id").groupby("category")["gross_revenue"].sum().reset_index()
        fig = px.pie(cat_rev, names="category", values="gross_revenue",
                     title="Revenue by Category",
                     color_discrete_sequence=px.colors.sequential.Blues_r)
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)

    col_c, col_d = st.columns(2)

    with col_c:
        # Promo vs non-promo
        promo_stats = sales.groupby("promo_flag")["units_sold"].mean().reset_index()
        promo_stats["label"] = promo_stats["promo_flag"].map({0: "No Promo", 1: "Promo"})
        fig = px.bar(promo_stats, x="label", y="units_sold",
                     title=f"Promo Uplift: +{((promo_stats.loc[1,'units_sold']/promo_stats.loc[0,'units_sold'])-1)*100:.0f}%",
                     color="label",
                     color_discrete_sequence=["#94a3b8", "#1a56db"])
        fig.update_layout(showlegend=False, height=300)
        st.plotly_chart(fig, use_container_width=True)

    with col_d:
        # Monthly seasonality
        monthly = sales.groupby("month")["units_sold"].mean().reset_index()
        month_labels = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
        monthly["month_name"] = monthly["month"].apply(lambda x: month_labels[x-1])
        fig = px.bar(monthly, x="month_name", y="units_sold",
                     title="Avg Daily Units by Month",
                     color="units_sold", color_continuous_scale="Blues")
        fig.update_layout(height=300, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════
# PAGE 2 – Demand Forecast
# ═══════════════════════════════════════════════════════════════
elif page == "🔮 Demand Forecast":
    st.title("🔮 SKU-Level Demand Forecast")
    st.caption("4-week forward forecast using XGBoost model")

    sku_list = sorted(forecast["sku_id"].unique())
    selected_sku = st.selectbox("Select SKU", sku_list)

    sku_hist = weekly[weekly["sku_id"] == selected_sku].copy()
    sku_fc = forecast[forecast["sku_id"] == selected_sku].copy()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=sku_hist["week_start"], y=sku_hist["weekly_units"],
        name="Historical", line=dict(color="#1a56db", width=2)
    ))
    fig.add_trace(go.Scatter(
        x=sku_fc["forecast_week"], y=sku_fc["forecasted_units"],
        name="Forecast", line=dict(color="#f59e0b", width=2, dash="dash"),
        mode="lines+markers", marker=dict(size=8)
    ))
    fig.update_layout(
        title=f"Weekly Demand: {selected_sku}",
        xaxis_title="Week", yaxis_title="Units",
        height=400, legend=dict(orientation="h", y=1.1)
    )
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("4-Week Forecast")
        st.dataframe(sku_fc[["forecast_week", "forecasted_units"]].rename(
            columns={"forecast_week": "Week", "forecasted_units": "Forecast (Units)"}
        ).set_index("Week"), use_container_width=True)

    with col2:
        sku_m = metrics[metrics["sku_id"] == selected_sku]
        if not sku_m.empty:
            st.subheader("Model Accuracy")
            st.metric("MAPE", f"{sku_m.iloc[0]['mape']:.1f}%")
            st.metric("MAE", f"{sku_m.iloc[0]['mae']:.1f} units")
            st.metric("Forecast vs Actual", f"{sku_m.iloc[0]['predicted_total']:.0f} / {sku_m.iloc[0]['actual_total']:.0f}")

    # Feature importance
    st.subheader("Top Demand Drivers")
    top_imp = importance.head(15)
    fig = px.bar(top_imp, x="importance", y="feature", orientation="h",
                 color="importance", color_continuous_scale="Blues",
                 title="Top 15 Feature Importances")
    fig.update_layout(height=400, yaxis=dict(autorange="reversed"), coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════
# PAGE 3 – Inventory Recommendations
# ═══════════════════════════════════════════════════════════════
elif page == "📦 Inventory Recommendations":
    st.title("📦 Inventory Replenishment Recommendations")

    # Summary
    col1, col2, col3, col4 = st.columns(4)
    kpi_card(col1, filtered["action_required"].sum(), "Reorder Now")
    kpi_card(col2, filtered["overstock_flag"].sum(), "Overstocked")
    kpi_card(col3, filtered["stockout_risk"].sum(), "Stockout Risk")
    kpi_card(col4, f"₹{(filtered['recommended_order_qty']*filtered['cost_price']).sum()/1e5:.1f}L", "Order Value")

    st.divider()

    # Urgent reorder table
    st.subheader("🚨 Immediate Reorder Required")
    urgent = filtered[filtered["action_required"]].sort_values("priority_score", ascending=False)
    display_cols = ["sku_id", "sku_name", "abc_xyz", "current_stock", "recommended_rop",
                    "recommended_safety_stock", "recommended_order_qty", "days_of_cover",
                    "replenishment_strategy"]
    available_cols = [c for c in display_cols if c in urgent.columns]
    st.dataframe(urgent[available_cols].reset_index(drop=True), use_container_width=True)

    # Days of cover distribution
    col_e, col_f = st.columns(2)
    with col_e:
        fig = px.histogram(filtered, x="days_of_cover", nbins=20,
                           title="Days of Cover Distribution",
                           color_discrete_sequence=["#1a56db"])
        fig.add_vline(x=14, line_dash="dash", line_color="red",
                      annotation_text="14d threshold")
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col_f:
        fig = px.scatter(filtered, x="current_stock", y="recommended_order_qty",
                         color="abc_class", size="inventory_value",
                         hover_data=["sku_id", "sku_name"],
                         title="Current Stock vs Recommended Order",
                         color_discrete_map={"A": "#1a56db", "B": "#f59e0b", "C": "#94a3b8"})
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    # Full recommendation table
    with st.expander("Full Inventory Recommendations Table"):
        st.dataframe(filtered[available_cols + ["stockout_risk_label", "overstock_label"]].reset_index(drop=True),
                     use_container_width=True)


# ═══════════════════════════════════════════════════════════════
# PAGE 4 – ABC/XYZ Classification
# ═══════════════════════════════════════════════════════════════
elif page == "🏷️ ABC/XYZ Classification":
    st.title("🏷️ SKU Classification: ABC / XYZ")

    col1, col2 = st.columns(2)

    with col1:
        abc_counts = classification["abc_class"].value_counts().reset_index()
        fig = px.pie(abc_counts, names="abc_class", values="count",
                     title="ABC Distribution",
                     color_discrete_sequence=["#1a56db", "#60a5fa", "#bfdbfe"])
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        xyz_counts = classification["xyz_class"].value_counts().reset_index()
        fig = px.bar(xyz_counts, x="xyz_class", y="count",
                     title="XYZ Distribution (Demand Variability)",
                     color="xyz_class",
                     color_discrete_map={"X": "#22c55e", "Y": "#f59e0b", "Z": "#ef4444"})
        fig.update_layout(height=350, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    # ABC/XYZ matrix heatmap
    matrix = classification.groupby(["abc_class", "xyz_class"]).size().unstack(fill_value=0)
    fig = px.imshow(matrix, text_auto=True, color_continuous_scale="Blues",
                    title="ABC × XYZ SKU Matrix",
                    labels={"x": "XYZ Class", "y": "ABC Class", "color": "SKU Count"})
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)

    # Revenue by ABC
    col3, col4 = st.columns(2)
    with col3:
        abc_rev = classification.groupby("abc_class")["total_revenue"].sum().reset_index()
        fig = px.bar(abc_rev, x="abc_class", y="total_revenue",
                     title="Revenue by ABC Class",
                     color="abc_class",
                     color_discrete_map={"A": "#1a56db", "B": "#60a5fa", "C": "#bfdbfe"})
        fig.update_layout(height=300, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        fig = px.scatter(classification, x="total_revenue", y="cv",
                         color="abc_xyz", hover_data=["sku_id"],
                         title="Revenue vs Demand Variability (CV)",
                         labels={"total_revenue": "Total Revenue (₹)", "cv": "CV (Variability)"})
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Full Classification Table")
    st.dataframe(
        classification.sort_values("total_revenue", ascending=False).reset_index(drop=True),
        use_container_width=True
    )


# ═══════════════════════════════════════════════════════════════
# PAGE 5 – Model Performance
# ═══════════════════════════════════════════════════════════════
elif page == "🤖 Model Performance":
    st.title("🤖 Demand Forecasting Model Performance")

    col1, col2, col3 = st.columns(3)
    best = model_eval.sort_values("MAPE").iloc[0]
    kpi_card(col1, f"{best['MAPE']:.1f}%", "Best MAPE", delta=f"Model: {best['model']}")
    kpi_card(col2, f"{best['MAE']:.1f}", "Best MAE (units)")
    kpi_card(col3, f"{best['RMSE']:.1f}", "Best RMSE (units)")

    # Model comparison
    fig = go.Figure(data=[
        go.Bar(name="MAE", x=model_eval["model"], y=model_eval["MAE"], marker_color="#1a56db"),
        go.Bar(name="RMSE", x=model_eval["model"], y=model_eval["RMSE"], marker_color="#60a5fa"),
    ])
    fig.update_layout(title="Model Comparison: MAE vs RMSE", barmode="group", height=350)
    st.plotly_chart(fig, use_container_width=True)

    # Per-SKU MAPE distribution
    col_g, col_h = st.columns(2)
    with col_g:
        fig = px.histogram(metrics, x="mape", nbins=20,
                           title="Per-SKU MAPE Distribution",
                           color_discrete_sequence=["#1a56db"])
        fig.add_vline(x=metrics["mape"].median(), line_dash="dash",
                      annotation_text=f"Median: {metrics['mape'].median():.1f}%")
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col_h:
        fig = px.scatter(metrics, x="actual_total", y="predicted_total",
                         hover_data=["sku_id"],
                         title="Actual vs Predicted (Test Period)",
                         labels={"actual_total": "Actual", "predicted_total": "Predicted"})
        max_val = max(metrics["actual_total"].max(), metrics["predicted_total"].max())
        fig.add_shape(type="line", x0=0, y0=0, x1=max_val, y1=max_val,
                      line=dict(color="red", dash="dash"))
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Per-SKU Forecast Accuracy")
    st.dataframe(
        metrics.sort_values("mape").reset_index(drop=True),
        use_container_width=True
    )
