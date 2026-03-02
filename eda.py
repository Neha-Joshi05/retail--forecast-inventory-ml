import pandas as pd
import matplotlib.pyplot as plt

# ===============================
# 1️⃣ Load Dataset
# ===============================
df = pd.read_csv("retail_data.csv", parse_dates=["date"])

print("========== BASIC INFO ==========")
print("Shape:", df.shape)
print("\nColumns:\n", df.columns)
print("\nFirst 5 rows:\n", df.head())


# ===============================
# 2️⃣ Data Quality Checks
# ===============================
print("\n========== DATA QUALITY CHECKS ==========")

# Missing values
print("\nMissing values:\n", df.isnull().sum())

# Duplicate check
duplicates = df.duplicated(["store_id","item_id","date"]).sum()
print("\nDuplicate rows:", duplicates)

# Negative quantity check
negative = (df["qty_sold"] < 0).sum()
print("Negative qty rows:", negative)

# Basic statistics
print("\nStatistics of qty_sold:\n", df["qty_sold"].describe())


# ===============================
# 3️⃣ Remove Stockout-Censored Demand
# ===============================
clean_df = df[df["stockout_flag"] == 0].copy()

print("\nAfter removing stockouts:", clean_df.shape)


# ===============================
# 4️⃣ Sales Trend Visualization
# ===============================
sample = clean_df[
    (clean_df["store_id"] == "S1") &
    (clean_df["item_id"] == "I1")
]

sample = sample.sort_values("date")

plt.figure(figsize=(12,5))
plt.plot(sample["date"], sample["qty_sold"])
plt.title("Sales Trend - Store S1, Item I1")
plt.xlabel("Date")
plt.ylabel("Quantity Sold")
plt.grid(True)
plt.show()


# ===============================
# 5️⃣ Zero Demand Share (Intermittency Check)
# ===============================
p_zero = df.groupby("item_id")["qty_sold"].apply(lambda x: (x == 0).mean())

print("\n========== ZERO DEMAND SHARE PER SKU ==========")
print(p_zero)

print("\nEDA Completed Successfully ✅")