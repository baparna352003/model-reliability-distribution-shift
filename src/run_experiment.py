"""Run a reproducible experiment on model behaviour under input distribution shift.

This is an educational synthetic-data experiment, not a production ML system.
Run from the repository root:
    python src/run_experiment.py
"""

from pathlib import Path
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
RANDOM_STATE = 42


def expected_calibration_error(y_true, probabilities, n_bins=10):
    """Compute a simple top-label ECE for a binary classifier."""
    confidences = np.max(probabilities, axis=1)
    predictions = np.argmax(probabilities, axis=1)
    correct = (predictions == y_true).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for bin_index in range(n_bins):
        lower = bin_edges[bin_index]
        upper = bin_edges[bin_index + 1]
        if bin_index == n_bins - 1:
            in_bin = (confidences >= lower) & (confidences <= upper)
        else:
            in_bin = (confidences >= lower) & (confidences < upper)

        if np.any(in_bin):
            bin_accuracy = np.mean(correct[in_bin])
            bin_confidence = np.mean(confidences[in_bin])
            ece += np.mean(in_bin) * abs(bin_accuracy - bin_confidence)

    return float(ece)


def make_shifted_copy(X, severity):
    """Apply a deterministic scale-and-offset perturbation to selected features.

    The same transformation is applied to every test row. Labels are retained.
    This is a controlled input stress test, not a universal shift simulator.
    """
    X_shifted = X.copy()
    shifted_columns = [0, 1, 2]
    X_shifted[:, shifted_columns] = (
        X_shifted[:, shifted_columns] * (1.0 + severity)
        + severity
    )
    return X_shifted


def evaluate_model(model_name, model, X, y, condition):
    probabilities = model.predict_proba(X)
    predictions = np.argmax(probabilities, axis=1)
    positive_probabilities = probabilities[:, 1]

    return {
        "model": model_name,
        "condition": condition,
        "accuracy": accuracy_score(y, predictions),
        "average_confidence": np.max(probabilities, axis=1).mean(),
        "brier_score": brier_score_loss(y, positive_probabilities),
        "ece": expected_calibration_error(y, probabilities),
        "samples": len(y),
    }


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Reproducible synthetic tabular dataset. All features are numeric.
    X, y = make_classification(
        n_samples=8000,
        n_features=10,
        n_informative=6,
        n_redundant=2,
        n_repeated=0,
        n_classes=2,
        n_clusters_per_class=2,
        class_sep=1.1,
        flip_y=0.02,
        random_state=RANDOM_STATE,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    models = {
        "Logistic Regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=1500, random_state=RANDOM_STATE)),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    for model in models.values():
        model.fit(X_train, y_train)

    test_conditions = {
        "IID": X_test,
        "Mild shift": make_shifted_copy(X_test, severity=0.35),
        "Strong shift": make_shifted_copy(X_test, severity=0.80),
    }

    records = []
    for model_name, model in models.items():
        safe_name = (
            "logistic_regression"
            if model_name == "Logistic Regression"
            else "random_forest"
        )
        joblib.dump(model, MODELS_DIR / f"{safe_name}.joblib")

        for condition, X_condition in test_conditions.items():
            records.append(
                evaluate_model(
                    model_name=model_name,
                    model=model,
                    X=X_condition,
                    y=y_test,
                    condition=condition,
                )
            )

    results = pd.DataFrame(records)
    results.to_csv(RESULTS_DIR / "experiment_results.csv", index=False)

    # Plot accuracy by test condition.
    accuracy_pivot = results.pivot(
        index="condition", columns="model", values="accuracy"
    ).reindex(["IID", "Mild shift", "Strong shift"])
    ax = accuracy_pivot.plot(kind="bar", figsize=(8, 5), ylim=(0, 1))
    ax.set_title("Accuracy under different test conditions")
    ax.set_xlabel("Test condition")
    ax.set_ylabel("Accuracy")
    ax.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "accuracy_comparison.png", dpi=180, bbox_inches="tight")
    plt.close()

    # Plot average confidence by test condition.
    confidence_pivot = results.pivot(
        index="condition", columns="model", values="average_confidence"
    ).reindex(["IID", "Mild shift", "Strong shift"])
    ax = confidence_pivot.plot(kind="bar", figsize=(8, 5), ylim=(0, 1))
    ax.set_title("Average prediction confidence under shift")
    ax.set_xlabel("Test condition")
    ax.set_ylabel("Average maximum class probability")
    ax.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confidence_comparison.png", dpi=180, bbox_inches="tight")
    plt.close()

    # Plot calibration error (lower is better).
    ece_pivot = results.pivot(
        index="condition", columns="model", values="ece"
    ).reindex(["IID", "Mild shift", "Strong shift"])
    ax = ece_pivot.plot(kind="bar", figsize=(8, 5))
    ax.set_title("Expected calibration error under distribution shift")
    ax.set_xlabel("Test condition")
    ax.set_ylabel("Expected calibration error (ECE)")
    ax.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "calibration_error_comparison.png", dpi=180, bbox_inches="tight")
    plt.close()

    summary_lines = [
        "MODEL RELIABILITY UNDER DATA DISTRIBUTION SHIFT",
        "Synthetic-data experiment | Random seed: 42",
        "",
        "Results:",
        results.to_string(index=False, float_format=lambda value: f"{value:.4f}"),
        "",
        "Interpretation reminder:",
        "These results describe this synthetic experiment only. They do not prove",
        "real-world reliability, safety, or performance on external datasets.",
    ]
    (RESULTS_DIR / "run_summary.txt").write_text(
        "\n".join(summary_lines), encoding="utf-8"
    )

    print("\nExperiment completed.")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSaved results to: {RESULTS_DIR}")
    print(f"Saved models to:  {MODELS_DIR}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Experiment failed: {exc}", file=sys.stderr)
        raise
