"""Independent local held-out test evaluations for MetaModel I and II.

Read the label-free GPU predictions and the locally retained ground truth.
No inference, training, model loading, or GPU is required.
"""
from pathlib import Path
import hashlib
import io
import json
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    log_loss,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

ORIGINAL_JOB_ID = "c0249ffe27af04c38a0e"
EXPECTED_TEST_COUNT = 7284


def _evaluate_test(project_root, drive_root, model, original_job_id):
    """Evaluate one model using its own labels, predictions, and output folder."""
    project_root = Path(project_root).resolve()
    drive_root = Path(drive_root)

    candidates = list(
        (project_root / "metamodel_runs").glob(
            f"*/{original_job_id}/manifest.json"
        )
    )
    if len(candidates) != 1:
        raise ValueError("Original split manifest not found or ambiguous.")

    split_root = candidates[0].parent
    model_root = split_root / "held_out_test_evaluation" / f"Model_{model}"
    model_name = f"MetaModel {model}"
    model_label = f"{model_name} — {'T0' if model == 'I' else 'T3'}"

    # Load the locally retained ground truth.
    truth = pd.read_csv(
        model_root / "handoff" / "test_prepared.csv",
        keep_default_na=False,
    )

    # Load and verify the corresponding label-free GPU predictions.
    archive = drive_root / f"test_predictions_model_{model}.zip"
    with zipfile.ZipFile(archive) as z:
        manifest = json.loads(z.read("result_manifest.json"))
        predictions_bytes = z.read("predictions.csv")

    if manifest["model"] != f"MetaModel_{model}":
        raise ValueError("Prediction archive belongs to a different model.")
    if hashlib.sha256(predictions_bytes).hexdigest() != manifest["predictions_sha256"]:
        raise ValueError("GPU prediction checksum mismatch.")

    predictions = pd.read_csv(io.BytesIO(predictions_bytes))

    # Match the predictions and labels article by article.
    if not truth["row_id"].is_unique or not predictions["row_id"].is_unique:
        raise ValueError("Duplicate article IDs.")
    if set(truth["row_id"]) != set(predictions["row_id"]):
        raise ValueError("Test labels and predictions contain different article IDs.")

    results = truth.merge(predictions, on="row_id", validate="one_to_one")
    if len(results) != EXPECTED_TEST_COUNT:
        raise ValueError(f"Expected {EXPECTED_TEST_COUNT} test articles.")

    y_true = results["label"].to_numpy(dtype=int)
    scores = results["transformer_score"].to_numpy(dtype=np.float64)
    if set(y_true) != {0, 1} or not np.isfinite(scores).all():
        raise ValueError("Invalid test labels or prediction scores.")

    y_pred = (scores > 0).astype(int)
    if not np.array_equal(y_pred, results["prediction"].to_numpy()):
        raise ValueError("Saved prediction labels do not match prediction scores.")

    probability_real = np.exp(-np.logaddexp(0, -scores))
    test_loss = np.logaddexp(0, np.where(y_true == 1, -scores, scores)).mean()

    # Same metrics and definitions as the original notebook evaluation.
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    metrics = {"model": model_label}
    if model == "II":
        metrics["variant"] = manifest["input_manifest"]["variant"]
    metrics.update({
        "best_epoch": manifest["input_manifest"]["best_epoch"],
        "test_articles": len(results),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "test_loss": float(test_loss),
        "log_loss": float(log_loss(y_true, probability_real, labels=[0, 1])),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    })

    report = pd.DataFrame(
        classification_report(
            y_true, y_pred,
            labels=[0, 1],
            target_names=["Fake News", "Real News"],
            output_dict=True,
            zero_division=0,
        )
    ).T

    # Assign the concrete outcomes. The string default is required for
    # compatibility with NumPy's dtype rules for string choices.
    results["probability_real"] = probability_real
    results["outcome"] = np.select(
        [
            (y_true == 0) & (y_pred == 0),
            (y_true == 0) & (y_pred == 1),
            (y_true == 1) & (y_pred == 0),
            (y_true == 1) & (y_pred == 1),
        ],
        ["TN", "FP", "FN", "TP"],
        default="UNKNOWN",
    )
    if results["outcome"].eq("UNKNOWN").any():
        raise ValueError("Unclassified prediction outcome.")

    # Preserve the existing, separate output structure.
    output = model_root / "evaluation"
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    report.to_csv(output / "classification_report.csv")
    results.to_csv(output / "test_predictions.csv", index=False)

    for outcome in ("TN", "FP", "FN", "TP"):
        cases = results.loc[results["outcome"] == outcome]
        cases.to_csv(output / f"{outcome}.csv", index=False)

    # Show and save the original confusion matrix.
    display(pd.DataFrame([metrics]))
    display(report)

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Fake News", "Real News"],
    ).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{model_name} — Held-Out Test Confusion Matrix")
    plt.tight_layout()
    fig.savefig(output / "confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    for outcome in ("TN", "FP", "FN", "TP"):
        print(outcome, ":", int(results["outcome"].eq(outcome).sum()))

    print("\nFalse Positives")
    display(results.loc[results["outcome"] == "FP"].head(5))
    print("\nFalse Negatives")
    display(results.loc[results["outcome"] == "FN"].head(5))
    print("\nResults saved:", output)

    return metrics, results


def evaluate_model_i_test(
    project_root,
    drive_root,
    original_job_id=ORIGINAL_JOB_ID,
):
    """Evaluate MetaModel I (T0) independently of MetaModel II."""
    return _evaluate_test(project_root, drive_root, "I", original_job_id)


def evaluate_model_ii_test(
    project_root,
    drive_root,
    original_job_id=ORIGINAL_JOB_ID,
):
    """Evaluate MetaModel II (T3) independently of MetaModel I."""
    return _evaluate_test(project_root, drive_root, "II", original_job_id)
