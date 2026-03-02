import pandas as pd
import numpy as np

np.random.seed(42)

# Stores and items
stores = ["S1", "S2", "S3"]
items = ["I1", "I2", "I3", "I4", "I5"]

# 2 years daily data
dates = pd.date_range(start="2023-01-01", end="2024-12-31", freq="D")

data = []

for store in stores:
    for item in items:
        base_demand = np.random.randint(30, 120)

        for date in dates:

            # Seasonality (yearly pattern)
            seasonality = 15 * np.sin(2 * np.pi * date.dayofyear / 365)

            # Promotion
            promo = np.random.binomial(1, 0.1)

            # Random noise
            noise = np.random.normal(0, 10)

            qty = base_demand + seasonality + promo*20 + noise

            qty = max(0, int(qty))

            # Random stockout (3% chance)
            stockout = np.random.binomial(1, 0.03)
            if stockout == 1:
                qty = 0

            price = np.random.uniform(80, 120)

            data.append([
                store,
                item,
                date,
                qty,
                promo,
                price,
                stockout
            ])

df = pd.DataFrame(data, columns=[
    "store_id",
    "item_id",
    "date",
    "qty_sold",
    "on_promo",
    "price",
    "stockout_flag"
])

df.to_csv("retail_data.csv", index=False)

print("Dataset created successfully!")