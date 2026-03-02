import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error
import joblib

# ===============================
# 1️⃣ Load Feature Data
# ===============================
df = pd.read_csv("retail_features.csv")

print("Data loaded:", df.shape)

# ===============================
# 2️⃣ Define Features & Target
# ===============================
target = "qty_sold"

feature_cols = [col for col in df.columns 
                if col not in ["qty_sold", "date", "store_id", "item_id"]]

X = df[feature_cols]
y = df[target]

# Group by store-item (important for retail)
groups = df["store_id"] + "_" + df["item_id"]

# ===============================
# 3️⃣ Train-Test Split (Grouped)
# ===============================
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

print("Train size:", X_train.shape)
print("Test size:", X_test.shape)

# ===============================
# 4️⃣ Train Model
# ===============================
model = RandomForestRegressor(
    n_estimators=300,
    max_depth=12,
    n_jobs=-1,
    random_state=42
)

model.fit(X_train, y_train)

# ===============================
# 5️⃣ Evaluate Model
# ===============================
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)

print("MAE:", round(mae, 2))

# ===============================
# 6️⃣ Save Model
# ===============================
joblib.dump(model, "model.pkl")

print("Model Saved Successfully ✅")