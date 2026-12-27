"""Synthetic card transactions.

Fraud follows several overlapping patterns and some labels are noisy, so no
single feature separates the classes. The data is not drawn from real accounts.
"""

import numpy as np
import pandas as pd

CATEGORIES = ["grocery", "fuel", "restaurant", "electronics", "travel", "online"]


def generate(n: int = 40_000, fraud_rate: float = 0.015, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_customers = max(n // 40, 1)
    customer = rng.integers(0, n_customers, n)
    typical = rng.lognormal(3.4, 0.5, n_customers)[customer]
    fraud = rng.random(n) < fraud_rate
    # 0: account takeover, 1: card testing, 2: stolen card used nearby
    pattern = rng.choice(3, n, p=[0.45, 0.3, 0.25])

    amount = typical * rng.lognormal(0, 0.6, n)
    hour = rng.normal(14, 4.5, n) % 24
    distance = rng.exponential(12, n)
    recent = rng.poisson(0.6, n)
    category = rng.choice(CATEGORIES, n, p=[0.3, 0.15, 0.2, 0.08, 0.07, 0.2])

    takeover, testing, stolen = (fraud & (pattern == k) for k in range(3))
    amount[takeover] *= rng.lognormal(1.2, 0.6, takeover.sum())
    distance[takeover] += rng.exponential(250, takeover.sum())
    hour[takeover] = rng.normal(2, 4, takeover.sum()) % 24
    amount[testing] = rng.lognormal(0.8, 0.6, testing.sum())
    recent[testing] += rng.poisson(4, testing.sum())
    amount[stolen] *= rng.lognormal(0.6, 0.5, stolen.sum())
    category[stolen] = rng.choice(["electronics", "online", "travel"], stolen.sum())

    start = pd.Timestamp("2026-01-01")
    day = np.sort(rng.integers(0, 180, n))
    return pd.DataFrame(
        {
            "timestamp": start + pd.to_timedelta(day * 24 + hour, unit="h"),
            "amount": amount.round(2),
            "typical_amount": typical.round(2),
            "distance_km": distance.round(1),
            "transactions_last_hour": recent,
            "category": category,
            "is_fraud": fraud.astype(int),
        }
    ).sort_values("timestamp", ignore_index=True)
