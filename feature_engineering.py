import pandas as pd
import numpy as np

# ===============================
# 1️⃣ Load Clean Data
# ===============================
df = pd.read_csv("retail_data.csv", parse_dates=["date"])

# Remove stockouts
df = df[df["stockout_flag"] == 0].copy()

print("Data loaded:", df.shape)


# ===============================
# 2️⃣ Feature Engineering Function
# ===============================
def create_features(group):

    group = group.sort_values("date")

    # Lag features
    group["lag_1"] = group["qty_sold"].shift(1)
    group["lag_7"] = group["qty_sold"].shift(7)
    group["lag_14"] = group["qty_sold"].shift(14)

    # Rolling averages
    group["roll_mean_7"] = group["qty_sold"].shift(1).rolling(7).mean()
    group["roll_mean_14"] = group["qty_sold"].shift(1).rolling(14).mean()
    group["roll_mean_28"] = group["qty_sold"].shift(1).rolling(28).mean()

    # Rolling std (volatility)
    group["roll_std_7"] = group["qty_sold"].shift(1).rolling(7).std()

    # Calendar features
    group["day_of_week"] = group["date"].dt.dayofweek
    group["week_of_year"] = group["date"].dt.isocalendar().week.astype(int)

    return group


# Apply per store-item
df = df.groupby(["store_id", "item_id"], group_keys=False).apply(create_features)

# Remove rows with NaN (because of shifting)
df = df.dropna()

print("After feature engineering:", df.shape)


# ===============================
# 3️⃣ Save Processed Data
# ===============================
df.to_csv("retail_features.csv", index=False)

print("Feature Engineering Completed ✅")