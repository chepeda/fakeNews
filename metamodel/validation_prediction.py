"""Local handoff and submission export for the external validation dataset.

Use only the already selected MetaModel II-B, epoch 10, with unchanged
P2 preprocessing and the original T3 window construction. No GPU inference
or model training is performed in this module.
"""
from pathlib import Path
import hashlib
import io
import json
import runpy
import shutil
import zipfile

import numpy as np
import pandas as pd
from IPython.display import display

from .split import read_original, file_digest
from .source import prepare
from .local import replace_csv_labels

MODEL_JOB_ID = "d023da6d5be8f74210e2"
VARIANT = "II_B_article_level"
BEST_EPOCH = 10
MODE = "p2_extended_cleaning"
EXPECTED_ARTICLES = 4956
MAX_LENGTH = 256
OVERLAP = 96


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path, data):
    Path(path).write_text(
        json.dumps(data, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def prepare_validation_handoff(project_root, drive_root):
    """Prepare label-free T3 windows for the original external validation CSV."""
    from tqdm.auto import tqdm
    from transformers import AutoTokenizer

    project_root = Path(project_root).resolve()
    drive_root = Path(drive_root)
    source = project_root / "dataset" / "validation_data.csv"
    model_root = drive_root / "runs_model_II" / MODEL_JOB_ID
    training_manifest = _read_json(model_root / "manifest.json")

    source_sha = file_digest(source)
    _require(
        source_sha == training_manifest["external_data_sha256"],
        "External validation CSV differs from the one used for local T3 analysis.",
    )
    original = read_original(source, external=True)
    _require(len(original) == EXPECTED_ARTICLES, "Unexpected external article count.")
    _require(
        original.row_id.tolist() == list(range(EXPECTED_ARTICLES)),
        "Original external row order is invalid.",
    )
    _require(set(original.label) == {2}, "Expected external placeholder labels of 2.")

    # Verify the model chosen by the user before external inference.
    folder = model_root / VARIANT
    done = _read_json(folder / "done.json")
    history = pd.read_csv(folder / "history.csv")
    epoch = int(history.loc[history["validation_loss"].idxmin(), "epoch"])
    _require(epoch == done["best_epoch"] == BEST_EPOCH, "Selected model epoch mismatch.")
    _require(
        (folder / "best_model" / "config.json").is_file(),
        "Selected exported model not found.",
    )

    # Reuse the exact original T3 implementation for preprocessing only.
    t3_path = drive_root / "model_II_train.py"
    _require(
        file_digest(t3_path) == training_manifest["module_sha256"],
        "Original T3 implementation hash mismatch.",
    )
    t3 = runpy.run_path(str(t3_path))
    _require(t3["CONFIG"] == training_manifest["config"], "T3 configuration mismatch.")
    _require(
        t3["MAX_LENGTH"] == MAX_LENGTH and t3["OVERLAP"] == OVERLAP,
        "Unexpected token limit or overlap.",
    )

    tokenizer = AutoTokenizer.from_pretrained(
        folder / "best_model", local_files_only=True, use_fast=True
    )
    prepared = prepare(original, MODE)
    prepared["original_title"] = original["title"].values
    prepared["original_text"] = original["text"].values

    output = project_root / "results" / "Model_II" / "validation_handoff"
    output.mkdir(parents=True, exist_ok=True)
    # The original labels (placeholders) and original texts remain local.
    prepared.to_csv(output / "validation_prepared.csv", index=False)

    # Export windows only, without labels.
    count_windows = 0
    with open(output / "validation_windows.jsonl", "w", encoding="utf-8") as file:
        for row in tqdm(
            prepared.itertuples(index=False),
            total=len(prepared),
            desc="Build external validation windows",
            unit="article",
        ):
            try:
                features, nt, nb = t3["article_features"](
                    tokenizer, row.title_raw, row.text_raw, overlap=OVERLAP
                )
            except ValueError as exc:
                raise ValueError(
                    f"Original T3 configuration is incompatible with external row {row.row_id}."
                ) from exc

            windows = [
                {"start": start, "end": end, "input_ids": feature["input_ids"]}
                for start, end, feature in features
            ]
            _require(
                bool(windows) and windows[0]["start"] == 0
                and windows[-1]["end"] == nb,
                f"Incomplete body coverage for external row {row.row_id}.",
            )
            _require(
                all(0 < len(w["input_ids"]) <= MAX_LENGTH for w in windows),
                f"Invalid sequence length for external row {row.row_id}.",
            )
            _require(
                all(a["end"] - b["start"] == OVERLAP
                    for a, b in zip(windows, windows[1:])),
                f"Invalid overlap for external row {row.row_id}.",
            )

            file.write(json.dumps({
                "row_id": int(row.row_id),
                "title_tokens": nt,
                "body_tokens": nb,
                "windows": windows,
            }) + "\n")
            count_windows += len(windows)

    manifest = {
        "dataset": "external_validation",
        "model": "MetaModel_II",
        "job_id": MODEL_JOB_ID,
        "variant": VARIANT,
        "best_epoch": BEST_EPOCH,
        "preprocessing": MODE,
        "articles": len(prepared),
        "windows": count_windows,
        "max_length": MAX_LENGTH,
        "overlap": OVERLAP,
        "aggregation": "mean_logit_difference",
        "external_data_sha256": source_sha,
        "module_sha256": training_manifest["module_sha256"],
        "validation_windows_sha256": file_digest(output / "validation_windows.jsonl"),
    }
    _write_json(output / "manifest.json", manifest)

    archive = output / "validation_inference_model_II.zip"
    temp = archive.with_suffix(".tmp")
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("manifest.json", "validation_windows.jsonl"):
            z.write(output / name, name)
    with zipfile.ZipFile(temp) as z:
        _require(z.testzip() is None, "Corrupt validation handoff archive.")
    temp.replace(archive)

    drive_archive = drive_root / archive.name
    drive_temp = drive_archive.with_suffix(".tmp")
    shutil.copy2(archive, drive_temp)
    _require(file_digest(archive) == file_digest(drive_temp), "Drive copy mismatch.")
    drive_temp.replace(drive_archive)

    print("External validation handoff completed")
    print("Model:", VARIANT)
    print("Best epoch:", BEST_EPOCH)
    print("Articles:", len(prepared))
    print("Windows:", count_windows)
    print("Overlap:", OVERLAP)
    print("Labels exported: False")
    print("Archive integrity: True")
    print("Google Drive handoff:", drive_archive)
    return drive_archive


def export_validation_predictions(project_root, drive_root):
    """Apply GPU predictions to a new CSV, preserving every non-label field."""
    project_root = Path(project_root).resolve()
    drive_root = Path(drive_root)
    output = project_root / "results" / "Model_II"
    handoff_dir = output / "validation_handoff"
    local_manifest = _read_json(handoff_dir / "manifest.json")
    local_archive = handoff_dir / "validation_inference_model_II.zip"
    source = project_root / "dataset" / "validation_data.csv"

    # Verify the original CSV and saved handoff have not changed.
    original_sha = file_digest(source)
    _require(
        original_sha == local_manifest["external_data_sha256"],
        "Original validation CSV has changed since handoff.",
    )
    original = read_original(source, external=True)
    _require(len(original) == EXPECTED_ARTICLES, "Unexpected external article count.")

    archive = drive_root / "validation_predictions_model_II.zip"
    with zipfile.ZipFile(archive) as z:
        result_manifest = json.loads(z.read("result_manifest.json"))
        raw_predictions = z.read("predictions.csv")

    _require(
        result_manifest["dataset"] == "external_validation"
        and result_manifest["model"] == "MetaModel_II",
        "Wrong prediction archive.",
    )
    _require(
        result_manifest["input_manifest"] == local_manifest,
        "Predictions were generated from a different handoff.",
    )
    _require(
        result_manifest["input_archive_sha256"] == file_digest(local_archive),
        "Original handoff archive hash mismatch.",
    )
    _require(
        hashlib.sha256(raw_predictions).hexdigest() == result_manifest["predictions_sha256"],
        "Prediction checksum mismatch.",
    )
    _require(
        local_manifest["variant"] == VARIANT
        and local_manifest["best_epoch"] == BEST_EPOCH,
        "Predictions do not belong to the selected external model.",
    )

    predictions = pd.read_csv(io.BytesIO(raw_predictions))
    _require(
        len(predictions) == EXPECTED_ARTICLES
        and predictions.row_id.is_unique
        and set(predictions.row_id) == set(original.row_id),
        "Incomplete or mismatched external predictions.",
    )
    predictions = predictions.sort_values("row_id").reset_index(drop=True)
    _require(
        predictions.row_id.tolist() == original.row_id.tolist(),
        "Prediction order differs from the original CSV.",
    )

    scores = predictions["transformer_score"].to_numpy(dtype=np.float64)
    _require(np.isfinite(scores).all(), "Non-finite prediction scores.")
    labels = (scores > 0).astype(int)
    _require(
        np.array_equal(labels, predictions["prediction"].to_numpy()),
        "Predicted labels do not match model scores.",
    )
    _require(set(labels).issubset({0, 1}), "Invalid predicted labels.")

    # Preserve the original CSV byte structure, changing only label fields.
    output.mkdir(parents=True, exist_ok=True)
    final_csv = output / "validation_data_predicted.csv"
    temporary_csv = output / "validation_data_predicted.tmp.csv"
    replace_csv_labels(source, temporary_csv, labels)
    _require(file_digest(source) == original_sha, "Original CSV was modified.")
    temporary_csv.replace(final_csv)

    # Keep detailed prediction scores separately, not in the submission CSV.
    details = predictions.copy()
    details["probability_real"] = np.exp(-np.logaddexp(0, -scores))
    details["confidence"] = np.exp(-np.logaddexp(0, -np.abs(scores)))
    details.to_csv(output / "validation_prediction_details.csv", index=False)

    counts = pd.Series(labels).value_counts().reindex([0, 1], fill_value=0)
    summary = pd.DataFrame({
        "predicted_label": [0, 1],
        "class": ["Fake News", "Real News"],
        "articles": counts.to_numpy(),
        "share": counts.to_numpy() / len(labels),
    })
    summary.to_csv(output / "validation_prediction_summary.csv", index=False)
    display(summary)
    print("Predictions exported:", len(labels))
    print("Original validation CSV unchanged: True")
    print("Submission CSV:", final_csv)
    return final_csv, details
