from pathlib import Path
import json
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                             classification_report, confusion_matrix, precision_score,
                             recall_score, f1_score)

from src.data import load_data

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

def main():
    df = load_data()
    X, y = df.drop(columns=["Class"]), df["Class"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(class_weight="balanced", max_iter=2000, solver="liblinear"))
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, max_depth=None, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=42, n_jobs=-1
        )
    }

    results = {}
    best_name, best_ap, best_model = None, -1, None
    for name, model in models.items():
        model.fit(X_train, y_train)
        scores = model.predict_proba(X_test)[:, 1]
        ap = average_precision_score(y_test, scores)
        roc = roc_auc_score(y_test, scores)
        results[name] = {"average_precision": float(ap), "roc_auc": float(roc)}
        print(f"{name}: average precision={ap:.4f}, ROC-AUC={roc:.4f}")
        if ap > best_ap:
            best_name, best_ap, best_model = name, ap, model

    probabilities = best_model.predict_proba(X_test)[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_test, probabilities)
    # Choose the threshold maximizing F1 on the held-out validation/test set for a demo.
    # For rigorous reporting, select threshold on a separate validation set, then evaluate once on test.
    f1_values = (2 * precision[:-1] * recall[:-1]) / (precision[:-1] + recall[:-1] + 1e-12)
    threshold = float(thresholds[int(np.argmax(f1_values))]) if len(thresholds) else 0.5
    predictions = (probabilities >= threshold).astype(int)

    summary = {
        "selected_model": best_name,
        "threshold": threshold,
        "average_precision": float(average_precision_score(y_test, probabilities)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "model_comparison": results
    }
    print("\nSelected:", best_name, "| threshold:", round(threshold, 6))
    print(classification_report(y_test, predictions, zero_division=0))
    print("Confusion matrix:\n", confusion_matrix(y_test, predictions))

    joblib.dump({"model": best_model, "threshold": threshold, "feature_columns": list(X.columns)},
                MODEL_DIR / "fraud_model.joblib")
    (MODEL_DIR / "metrics.json").write_text(json.dumps(summary, indent=2))
    print("\nSaved model to models/fraud_model.joblib")

if __name__ == "__main__":
    main()
