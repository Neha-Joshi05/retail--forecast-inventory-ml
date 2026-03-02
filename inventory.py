import numpy as np
from scipy.stats import norm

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

    # Z-score for service level
    z = norm.ppf(service_level)

    # Expected demand during lead time
    mu_L = np.sum(forecast[:lead_time])

    # Demand variability during lead time
    sigma_L = residual_std * np.sqrt(lead_time)

    # Safety Stock
    safety_stock = z * sigma_L

    # Reorder Point
    reorder_point = mu_L + safety_stock

    # Holding cost per unit
    H = unit_cost * holding_rate

    # EOQ Formula
    eoq = np.sqrt((2 * annual_demand * ordering_cost) / H)

    # Final order quantity decision
    order_qty = max(0, max(eoq, reorder_point - on_hand))

    return {
        "Safety Stock": round(safety_stock,2),
        "Reorder Point": round(reorder_point,2),
        "EOQ": round(eoq,2),
        "Recommended Order Qty": round(order_qty,2)
    }