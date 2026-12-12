"""Model evaluation metrics, classification report, and confusion matrix artifacts."""

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


@dataclass
class EvaluationResult:
    """Evaluation metrics and generated artifact file paths."""

    metrics: dict[str, float]
    artifact_paths: list[Path]
    report_dict: dict[str, object]


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prefix: str = "",
) -> dict[str, float]:
    """Calculate accuracy, precision, recall, and F1-score for predictions."""
    p = f"{prefix}_" if prefix else ""
    return {
        f"{p}accuracy": float(accuracy_score(y_true, y_pred)),
        f"{p}precision": float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        f"{p}recall": float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        f"{p}f1_score": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
    }


def save_confusion_matrix_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
    title: str = "MNIST Confusion Matrix",
) -> Path:
    """Render and save a labeled 10x10 confusion matrix PNG plot."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(10)))
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6), dpi=120)
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    classes = [str(i) for i in range(10)]
    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        title=title,
        ylabel="True Label",
        xlabel="Predicted Label",
    )

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def evaluate_model(
    model: object,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    artifacts_dir: Path,
    run_tag: str = "run",
) -> EvaluationResult:
    """Evaluate a trained classifier on validation and test sets and emit artifacts."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    y_val_pred = model.predict(X_val)
    y_test_pred = model.predict(X_test)

    val_metrics = compute_classification_metrics(y_val, y_val_pred, prefix="val")
    test_metrics = compute_classification_metrics(y_test, y_test_pred, prefix="test")

    # Top-level canonical metrics reflect held-out test performance
    top_metrics = {
        "accuracy": test_metrics["test_accuracy"],
        "precision": test_metrics["test_precision"],
        "recall": test_metrics["test_recall"],
        "f1_score": test_metrics["test_f1_score"],
    }
    all_metrics = {**top_metrics, **val_metrics, **test_metrics}

    cm_path = save_confusion_matrix_plot(
        y_test,
        y_test_pred,
        artifacts_dir / f"confusion_matrix_{run_tag}.png",
        title=f"MNIST Test Confusion Matrix (acc={test_metrics['test_accuracy']:.4f})",
    )

    report_text = classification_report(
        y_test,
        y_test_pred,
        labels=list(range(10)),
        zero_division=0,
    )
    report_dict = classification_report(
        y_test,
        y_test_pred,
        labels=list(range(10)),
        output_dict=True,
        zero_division=0,
    )

    report_txt_path = artifacts_dir / f"classification_report_{run_tag}.txt"
    report_txt_path.write_text(report_text, encoding="utf-8")

    report_json_path = artifacts_dir / f"classification_report_{run_tag}.json"
    report_json_path.write_text(
        json.dumps({"metrics": all_metrics, "classification_report": report_dict}, indent=2),
        encoding="utf-8",
    )

    return EvaluationResult(
        metrics=all_metrics,
        artifact_paths=[cm_path, report_txt_path, report_json_path],
        report_dict=report_dict,
    )
