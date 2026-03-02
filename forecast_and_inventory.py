import pandas as pd
import numpy as np
import joblib
from scipy.stats import norm

# ===============================
# 1️⃣ Load Data & Model
# ===============================
df = pd.read_csv("retail_features.csv", parse_dates=["date"])
model = joblib.load("retail_model.pkl")

print("Data & Model Loaded ✅")

# ===============================
# 2️⃣ Pick One Store & Item
# ===============================
store = "S1"
item = "I1"

sku_df = df[
    (df["store_id"] == store) &
    (df["item_id"] == item)
].sort_values("date")

print("Selected SKU data:", sku_df.shape)

# ===============================
# 3️⃣ Get Last 7 Days as Example Forecast Input
# ===============================
feature_cols = [col for col in df.columns 
                if col not in ["qty_sold", "date", "store_id", "item_id"]]

latest_data = sku_df.tail(7)

X_future = latest_data[feature_cols]

forecast = model.predict(X_future)

print("Next 7-Day Forecast:", forecast)

# ===============================
# 4️⃣ Calculate Residual Std (Model Error)
# ===============================
# Use entire dataset for rough residual estimate
X_all = df[feature_cols]
y_all = df["qty_sold"]

pred_all = model.predict(X_all)
residual_std = np.std(y_all - pred_all)

print("Residual Std Dev:", round(residual_std,2))

# ===============================
# 5️⃣ Inventory Policy Calculation
# ===============================
def inventory_policy(
        forecast,
        residual_std,
        on_hand,
        lead_time,
        service_level=0.95,
        annual_demand=10000,
        ordering_cost=500,
        unit_cost=100,
        holding_rate=0.2
):

    z = norm.ppf(service_level)

    mu_L = np.sum(forecast[:lead_time])
    sigma_L = residual_std * np.sqrt(lead_time)

    safety_stock = z * sigma_L
    reorder_point = mu_L + safety_stock

    H = unit_cost * holding_rate
    eoq = np.sqrt((2 * annual_demand * ordering_cost) / H)

    order_qty = max(0, max(eoq, reorder_point - on_hand))

    return {
        "Safety Stock": round(safety_stock,2),
        "Reorder Point": round(reorder_point,2),
        "EOQ": round(eoq,2),
        "Recommended Order Qty": round(order_qty,2)
    }

# Example assumptions
on_hand = 120
lead_time = 7

result = inventory_policy(
    forecast,
    residual_std,
    on_hand,
    lead_time
)

print("\nInventory Recommendation:")
for k, v in result.items():
    print(k, ":", v)