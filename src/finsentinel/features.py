"""Features shared by training and the API, so both see identical inputs."""

import numpy as np
import pandas as pd

from .data import CATEGORIES

FEATURES = [
    "log_amount",
    "amount_ratio",
    "log_distance",
    "transactions_last_hour",
    "hour_sin",
    "hour_cos",
    *[f"category_{c}" for c in CATEGORIES],
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    ts = pd.to_datetime(df["timestamp"])
    angle = 2 * np.pi * (ts.dt.hour + ts.dt.minute / 60) / 24
    out = pd.DataFrame(
        {
            "log_amount": np.log1p(df["amount"]),
            "amount_ratio": df["amount"] / df["typical_amount"].clip(lower=1),
            "log_distance": np.log1p(df["distance_km"]),
            "transactions_last_hour": df["transactions_last_hour"],
            "hour_sin": np.sin(angle),
            "hour_cos": np.cos(angle),
        },
        index=df.index,
    )
    for c in CATEGORIES:
        out[f"category_{c}"] = (df["category"] == c).astype(int)
    return out[FEATURES].astype(float)
