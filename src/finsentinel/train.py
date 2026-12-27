"""Train, choose a threshold and evaluate on the most recent transactions."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .data import generate
from .features import build_features


def time_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Oldest 60% trains, next 20% selects, newest 20% tests."""
    df = df.sort_values("timestamp", ignore_index=True)
    a, b = int(len(df) * 0.6), int(len(df) * 0.8)
    return df[:a], df[a:b], df[b:]


def best_f1_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-9, None)
    return float(thresholds[np.argmax(f1[:-1])])


def evaluate(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    pred = scores >= threshold
    metrics = {
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, scores),
        "pr_auc": average_precision_score(y, scores),
    }
    return {k: round(float(v), 4) for k, v in metrics.items()}


def train(df: pd.DataFrame, seed: int = 7) -> dict:
    parts = time_split(df)
    (x_tr, y_tr), (x_va, y_va), (x_te, y_te) = (
        (build_features(p), p["is_fraud"].to_numpy()) for p in parts
    )
    weight = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    models = {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)
        ),
        "xgboost": XGBClassifier(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            scale_pos_weight=weight**0.5,
            eval_metric="aucpr",
            random_state=seed,
            n_jobs=2,
        ),
    }
    results, fitted = {}, {}
    for name, model in models.items():
        model.fit(x_tr, y_tr)
        val = model.predict_proba(x_va)[:, 1]
        threshold = best_f1_threshold(y_va, val)
        test = evaluate(y_te, model.predict_proba(x_te)[:, 1], threshold)
        validation_pr_auc = float(average_precision_score(y_va, val))
        results[name] = {"validation_pr_auc": round(validation_pr_auc, 4), "test": test}
        fitted[name] = (model, threshold)
    # The winner is picked on validation data; the test set is only reported.
    winner = max(results, key=lambda k: results[k]["validation_pr_auc"])
    model, threshold = fitted[winner]
    return {"model": model, "threshold": threshold, "name": winner, "results": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=40_000)
    parser.add_argument("--csv", type=Path, help="train on your own CSV instead")
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    df = pd.read_csv(args.csv) if args.csv else generate(args.rows)
    bundle = train(df)
    args.out.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.out / "model.joblib")
    summary = {k: bundle[k] for k in ("name", "threshold", "results")}
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
