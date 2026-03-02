import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
import os 
st.write(os.listdir())

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(
    page_title="Retail AI Engine",
    layout="wide"
)

# -------------------------------------------------
# CUSTOM HEADER
# -------------------------------------------------
st.markdown("""
<h1 style='text-align: center; color: #00F5FF;'>
🚀 AI Retail Forecast & Inventory Engine
</h1>
""", unsafe_allow_html=True)

st.markdown("---")

# -------------------------------------------------
# LOAD MODEL & DATA
# -------------------------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("retail_features.csv")

@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

df = load_data()
model = load_model()

# -------------------------------------------------
# SIDEBAR
# -------------------------------------------------
st.sidebar.header("⚙️ Configuration")

store_id = st.sidebar.selectbox("Select Store", df["store_id"].unique())
item_id = st.sidebar.selectbox("Select Item", df["item_id"].unique())
lead_time = st.sidebar.slider("Lead Time (Days)", 1, 30, 7)
on_hand = st.sidebar.number_input("Current Inventory", value=120)

# -------------------------------------------------
# FILTER DATA
# -------------------------------------------------
data = df[(df["store_id"] == store_id) &
          (df["item_id"] == item_id)]

data = data.sort_values("date")

# -------------------------------------------------
# FORECAST NEXT 7 DAYS
# -------------------------------------------------
X = data.drop(columns=["qty_sold", "store_id", "item_id", "date"])
forecast = model.predict(X.tail(7))

residual_std = np.std(data["qty_sold"] - model.predict(X))

# -------------------------------------------------
# INVENTORY POLICY FUNCTION
# -------------------------------------------------
def inventory_policy(forecast, residual_std, on_hand, lead_time):
    avg_demand = np.mean(forecast)

    safety_stock = 1.65 * residual_std * np.sqrt(lead_time)
    reorder_point = (avg_demand * lead_time) + safety_stock

    demand_per_year = avg_demand * 365
    ordering_cost = 500
    holding_cost = 5

    eoq = np.sqrt((2 * demand_per_year * ordering_cost) / holding_cost)

    if on_hand < reorder_point:
        order_qty = eoq
    else:
        order_qty = 0

    return {
        "Safety Stock": safety_stock,
        "Reorder Point": reorder_point,
        "EOQ": eoq,
        "Recommended Order Qty": order_qty
    }

result = inventory_policy(forecast, residual_std, on_hand, lead_time)

# -------------------------------------------------
# DISPLAY FORECAST GRAPH
# -------------------------------------------------
forecast_df = pd.DataFrame({
    "Day": range(1, len(forecast)+1),
    "Forecasted Demand": forecast
})

fig = px.line(
    forecast_df,
    x="Day",
    y="Forecasted Demand",
    markers=True,
    title="📈 7-Day Demand Forecast"
)

st.plotly_chart(fig, use_container_width=True)

# -------------------------------------------------
# KPI METRICS
# -------------------------------------------------
st.markdown("## 📦 Inventory Recommendation")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Safety Stock", round(result["Safety Stock"], 2))
col2.metric("Reorder Point", round(result["Reorder Point"], 2))
col3.metric("EOQ", round(result["EOQ"], 2))
col4.metric("Recommended Order", round(result["Recommended Order Qty"], 2))

st.markdown("---")

# -------------------------------------------------
# RAW DATA OPTION
# -------------------------------------------------
if st.checkbox("Show Raw Data"):
    st.dataframe(data.tail(20))