"""CI retraining entry point for the BAF fraud model (run via `mlflow run`).

Trains a RandomForest with the hyperparameters selected in modelling_tuning.py,
logs with MLflow autolog plus held-out test metrics, and saves the model under
the run's `model` artifact path so CI can build a Docker image from it.
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")  # headless backend for CI

import mlflow
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_auc_score

TARGET = "fraud_bool"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n_estimators", type=int, default=200)
    p.add_argument("--max_depth", type=int, default=8)
    p.add_argument("--min_samples_leaf", type=int, default=50)
    p.add_argument("--data_dir", default="baf_preprocessing")
    return p.parse_args()


def load_split(data_dir, name):
    df = pd.read_csv(os.path.join(data_dir, f"{name}.csv"))
    return df.drop(columns=[TARGET]), df[TARGET]


def main():
    args = parse_args()
    X_train, y_train = load_split(args.data_dir, "train")
    X_test, y_test = load_split(args.data_dir, "test")

    # Autolog params + training metrics; the model is logged explicitly below so the
    # served pyfunc returns probabilities (needed for score/drift monitoring)
    mlflow.sklearn.autolog(log_models=False)

    # Inside `mlflow run`, start_run() attaches to the run the project created
    with mlflow.start_run():
        model = RandomForestClassifier(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            min_samples_leaf=args.min_samples_leaf,
            max_features="sqrt",
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        )
        model.fit(X_train, y_train)

        proba = model.predict_proba(X_test)[:, 1]
        pred = model.predict(X_test)
        metrics = {
            "test_roc_auc": roc_auc_score(y_test, proba),
            "test_pr_auc": average_precision_score(y_test, proba),
            "test_recall": recall_score(y_test, pred),
            "test_f1": f1_score(y_test, pred),
        }
        mlflow.log_metrics(metrics)

        # Serve probabilities [p_legit, p_fraud] instead of hard 0/1 labels
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            pyfunc_predict_fn="predict_proba",
            signature=infer_signature(X_test, model.predict_proba(X_test)),
            input_example=X_test.head(5),
        )
        for k, v in metrics.items():
            print(f"{k}: {v:.4f}")


if __name__ == "__main__":
    main()
