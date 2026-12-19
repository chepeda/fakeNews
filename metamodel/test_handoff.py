"""Independent held-out test handoffs for MetaModel I (T0) and II (T3).

No model weights are loaded, trained, or changed. Test labels stay local.
The two public functions do not depend on one another.
"""
from pathlib import Path
import json
import runpy
import shutil
import zipfile

import pandas as pd

from .split import read_original, file_digest
from .source import prepare

MODE = "p2_extended_cleaning"
ORIGINAL_JOB_ID = "c0249ffe27af04c38a0e"
MODEL_I_JOB_ID = "4f789b7e1d4222a025a7"
MODEL_II_JOB_ID = "d023da6d5be8f74210e2"
EXPECTED_TEST_COUNT = 7284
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
        encoding="utf-8"
    )


def _load_test_frame(project_root, original_job_id):
    """Load exactly the original held-out membership and apply P2."""
    candidates = list(
        (project_root / "metamodel_runs").glob(
            f"*/{original_job_id}/manifest.json"
        )
    )
    _require(len(candidates) == 1, "Original split manifest not found or ambiguous.")
    split_root = candidates[0].parent
    split_manifest = _read_json(candidates[0])
    _require(
        split_manifest["job_id"] == original_job_id,
        "Original job identity mismatch."
    )

    data_path = project_root / "dataset" / "data.csv"
    _require(
        file_digest(data_path) == split_manifest["source_data_sha256"],
        "Original dataset has changed."
    )
    test_ids = pd.read_csv(split_root / "held_out_test_ids.csv")["row_id"]
    development_ids = pd.read_csv(split_root / "split_roles.csv")["row_id"]
    _require(
        len(test_ids) == EXPECTED_TEST_COUNT
        and len(test_ids) == split_manifest["held_out_test_count"],
        "Unexpected held-out test count."
    )
    _require(test_ids.is_unique and not test_ids.isna().any(), "Invalid test IDs.")
    _require(
        set(test_ids).isdisjoint(development_ids),
        "Held-out test membership overlaps development data."
    )
    original = read_original(data_path)
    test_original = (
        original.set_index("row_id", drop=False)
        .loc[test_ids]
        .reset_index(drop=True)
    )
    _require(set(test_original["label"]) == {0, 1}, "Invalid test labels.")
    frame = prepare(test_original, MODE)
    frame["original_title"] = test_original["title"].values
    frame["original_text"] = test_original["text"].values
    _require(
        frame["row_id"].tolist() == test_ids.tolist(),
        "Prepared test order differs from original membership."
    )
    return split_root, split_manifest, frame


def _best_epoch(folder):
    """Verify that the exported model is the minimum-validation-loss model."""
    selection = _read_json(folder / "done.json")
    history = pd.read_csv(folder / "history.csv")
    epoch = int(history.loc[history["validation_loss"].idxmin(), "epoch"])
    _require(epoch == selection["best_epoch"], "Best epoch metadata mismatch.")
    _require(
        (folder / "best_model" / "config.json").is_file(),
        "Exported best model not found."
    )
    return epoch


def _publish(output, drive_root, manifest, archive_name, inputs):
    """Write and verify one model-specific, label-free handoff archive."""
    _write_json(output / "manifest.json", manifest)
    archive = output / archive_name
    temp = archive.with_suffix(".tmp")
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ["manifest.json", *inputs]:
            z.write(output / name, name)
    with zipfile.ZipFile(temp) as z:
        _require(z.testzip() is None, "Corrupt inference archive.")
        _require(
            set(z.namelist()) == {"manifest.json", *inputs},
            "Unexpected archive entries."
        )
    temp.replace(archive)
    drive_archive = drive_root / archive_name
    drive_temp = drive_archive.with_suffix(".tmp")
    shutil.copy2(archive, drive_temp)
    _require(file_digest(archive) == file_digest(drive_temp), "Drive copy mismatch.")
    drive_temp.replace(drive_archive)
    return drive_archive


def prepare_model_i_test_handoff(
    project_root,
    drive_root,
    original_job_id=ORIGINAL_JOB_ID,
    model_job_id=MODEL_I_JOB_ID,
):
    """Create only the Model I T0 handoff; requires no Model II artifacts."""
    project_root, drive_root = Path(project_root).resolve(), Path(drive_root)
    split_root, split_manifest, frame = _load_test_frame(project_root, original_job_id)

    model_root = drive_root / "runs" / model_job_id / MODE / "training"
    epoch = _best_epoch(model_root)
    setup = _read_json(model_root / "setup.json")
    _require(setup["config"]["max_length"] == MAX_LENGTH, "Unexpected Model I input limit.")

    output = split_root / "held_out_test_evaluation" / "Model_I" / "handoff"
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "test_prepared.csv", index=False)
    frame[["row_id", "title_raw", "text_raw"]].to_csv(
        output / "test_inputs.csv", index=False
    )
    manifest = {
        "model": "MetaModel_I",
        "job_id": model_job_id,
        "mode": MODE,
        "best_epoch": epoch,
        "test_articles": len(frame),
        "max_length": MAX_LENGTH,
        "truncation": "longest_first",
        "source_data_sha256": split_manifest["source_data_sha256"],
        "test_inputs_sha256": file_digest(output / "test_inputs.csv"),
    }
    drive_archive = _publish(
        output, drive_root, manifest, "test_inference_model_I.zip",
        ["test_inputs.csv"]
    )
    print("MetaModel I handoff completed")
    print("Best epoch:", epoch)
    print("Test articles:", len(frame))
    print("Maximum sequence length:", MAX_LENGTH)
    print("Ground-truth labels exported: False")
    print("Archive integrity: True")
    print("Google Drive handoff:", drive_archive)
    return drive_archive


def prepare_model_ii_test_handoff(
    project_root,
    drive_root,
    model_job_id=MODEL_II_JOB_ID,
):
    """Create only the Model II T3 handoff; no Model I trained weights are used."""
    from tqdm.auto import tqdm
    from transformers import AutoTokenizer

    project_root, drive_root = Path(project_root).resolve(), Path(drive_root)
    model_root = drive_root / "runs_model_II" / model_job_id
    training_manifest = _read_json(model_root / "manifest.json")
    t3_path = drive_root / "model_II_train.py"
    _require(
        file_digest(t3_path) == training_manifest["module_sha256"],
        "Original T3 module hash mismatch."
    )
    t3 = runpy.run_path(str(t3_path))
    _require(t3["CONFIG"] == training_manifest["config"], "T3 configuration mismatch.")
    _require(
        t3["MAX_LENGTH"] == MAX_LENGTH and t3["OVERLAP"] == OVERLAP,
        "Unexpected T3 input limit or overlap."
    )

    split_root, split_manifest, frame = _load_test_frame(
        project_root, training_manifest["original_job_id"]
    )
    _require(
        split_manifest["source_data_sha256"] == training_manifest["source_data_sha256"],
        "Model II dataset identity mismatch."
    )
    comparison = pd.read_csv(model_root / "model_II_comparison.csv")
    variant = comparison.loc[comparison["best_validation_loss"].idxmin(), "variant"]
    _require(variant in t3["VARIANTS"], "Unknown Model II variant.")
    model_folder = model_root / variant
    epoch = _best_epoch(model_folder)
    tokenizer = AutoTokenizer.from_pretrained(
        model_folder / "best_model", local_files_only=True
    )

    output = split_root / "held_out_test_evaluation" / "Model_II" / "handoff"
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "test_prepared.csv", index=False)

    total_windows = 0
    with open(output / "test_windows.jsonl", "w", encoding="utf-8") as f:
        for row in tqdm(
            frame.itertuples(index=False), total=len(frame),
            desc="Build Model II test windows"
        ):
            try:
                features, title_tokens, body_tokens = t3["article_features"](
                    tokenizer, row.title_raw, row.text_raw, overlap=OVERLAP
                )
            except ValueError as exc:
                raise ValueError(
                    f"Window construction failed for row {row.row_id}"
                ) from exc
            windows = [
                {"start": start, "end": end, "input_ids": feature["input_ids"]}
                for start, end, feature in features
            ]
            _require(
                bool(windows) and windows[0]["start"] == 0
                and windows[-1]["end"] == body_tokens,
                f"Incomplete body coverage for row {row.row_id}."
            )
            _require(
                all(0 < len(w["input_ids"]) <= MAX_LENGTH for w in windows),
                f"Invalid sequence length for row {row.row_id}."
            )
            _require(
                all(a["end"] - b["start"] == OVERLAP
                    for a, b in zip(windows, windows[1:])),
                f"Invalid overlap for row {row.row_id}."
            )
            record = {
                "row_id": int(row.row_id),
                "title_tokens": title_tokens,
                "body_tokens": body_tokens,
                "windows": windows,
            }
            f.write(json.dumps(record) + "\n")
            total_windows += len(windows)

    manifest = {
        "model": "MetaModel_II",
        "job_id": model_job_id,
        "variant": variant,
        "best_epoch": epoch,
        "test_articles": len(frame),
        "test_windows": total_windows,
        "max_length": MAX_LENGTH,
        "overlap": OVERLAP,
        "aggregation": "mean_logit_difference",
        "source_data_sha256": split_manifest["source_data_sha256"],
        "module_sha256": training_manifest["module_sha256"],
        "test_windows_sha256": file_digest(output / "test_windows.jsonl"),
    }
    drive_archive = _publish(
        output, drive_root, manifest, "test_inference_model_II.zip",
        ["test_windows.jsonl"]
    )
    print("MetaModel II handoff completed")
    print("Selected variant:", variant)
    print("Best epoch:", epoch)
    print("Test articles:", len(frame))
    print("Test windows:", total_windows)
    print("Maximum sequence length:", MAX_LENGTH)
    print("Overlap:", OVERLAP)
    print("Ground-truth labels exported: False")
    print("Archive integrity: True")
    print("Google Drive handoff:", drive_archive)
    return drive_archive
