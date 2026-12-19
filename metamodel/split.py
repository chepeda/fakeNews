"""Stratified data selection and split; raw model inputs remain unchanged."""
from pathlib import Path
import csv
import hashlib
import json
import re

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
BYLINE_RE = re.compile(r"^[^()]{0,60}\((reuters|ap|afp)\)\s*[-–—:]?\s*", re.IGNORECASE)
AGENCY_RE = re.compile(r"\b(reuters|associated press|afp)\b", re.IGNORECASE)
URL_RE = re.compile(r"https?://\S+|www\.\S+")


def detect_separator(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        header = f.readline()
    try:
        return csv.Sniffer().sniff(header, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def clean_duplicate_key(text):
    text = str(text)
    text = BYLINE_RE.sub("", text.strip())
    text = URL_RE.sub(" ", text)
    text = AGENCY_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def read_original(path="dataset/data.csv", external=False):
    """Use standard CSV parsing and retain original zero-based row IDs."""
    kwargs = {"dtype": str, "keep_default_na": False} if external else {}
    df = pd.read_csv(path, sep=detect_separator(path), **kwargs)
    required = {"title", "text", "label"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing columns: {required - set(df.columns)}")
    if "row_id" in df.columns:
        raise ValueError("Expected original CSV without an added row_id column.")
    df.insert(0, "row_id", df.index.astype(int))
    if external:
        if set(df.label) != {"2"}:
            raise ValueError("Expected external placeholder labels of 2.")
        df["label"] = df.label.astype(int)
    return df


def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def get_stratified_parts(path="dataset/data.csv", output_dir="metamodel_runs", verbose=True):
    """Apply ordered cleaning/filtering/split; return no held-out text.

    Cleaning is used only for the common eligibility/duplicate key. P0/P1/P2
    are applied separately later to the retained original titles and bodies.
    """
    raw = read_original(path)
    df = raw[raw["label"].isin([0, 1])].copy()
    df["label"] = df["label"].astype(int)
    key = (df["title"].fillna("").map(clean_duplicate_key) + " . " +
           df["text"].fillna("").map(clean_duplicate_key))
    short = key.str.len() <= 20
    eligible = df.loc[~short].copy()
    keys = key.loc[eligible.index]
    duplicate = keys.duplicated(keep="first")
    kept = eligible.loc[~duplicate].copy()
    idx_train, idx_test = train_test_split(kept.index, test_size=0.2,
                                           stratify=kept["label"], random_state=SEED)
    idx_fit, idx_dev = train_test_split(idx_train, test_size=0.1,
                                         stratify=kept.loc[idx_train, "label"], random_state=SEED)
    frames = {"train": kept.loc[idx_fit].copy(), "val": kept.loc[idx_dev].copy()}
    for frame in frames.values():
        frame["title"] = frame["title"].fillna("").astype(str)
        frame["text"] = frame["text"].fillna("").astype(str)
    test_ids = kept.loc[idx_test, "row_id"].astype(int).tolist()
    ids = {**{k: v.row_id.astype(int).tolist() for k, v in frames.items()}, "test": test_ids}
    assert len(set().union(*(set(v) for v in ids.values()))) == len(kept) == sum(map(len, ids.values()))
    counts = {"original": len(raw), "invalid_label": len(raw)-len(df),
              "short_content": int(short.sum()), "duplicates": int(duplicate.sum()),
              "retained": len(kept), **{k:len(v) for k,v in ids.items()}}
    fingerprint = {"strategy": "stratified_72_8_20_v1", "seed": SEED,
                   "source_data_sha256": file_digest(path),
                   "split_code_sha256": file_digest(__file__), "memberships": ids}
    run_id = "stratified_" + hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
    root = Path(output_dir) / run_id
    root.mkdir(parents=True, exist_ok=True)
    (root / "split_manifest.json").write_text(json.dumps({**fingerprint, "counts": counts}, indent=2), encoding="utf-8")
    pd.DataFrame([(i, role) for role, rows in ids.items() for i in rows],
                 columns=["row_id", "split"]).to_csv(root / "split_membership.csv", index=False)
    removed = [(int(i), "invalid_label") for i in raw.index[~raw.index.isin(df.index)]]
    removed += [(int(i), "short_content") for i in key.index[short]]
    removed += [(int(i), "duplicate_content") for i in keys.index[duplicate]]
    pd.DataFrame(removed, columns=["row_id", "reason"]).to_csv(root / "excluded_rows.csv", index=False)
    if verbose:
        for name, count in counts.items():
            print(f"{name}: {count:,}")
        print("Split run ID:", run_id)
        expected = (39942, 36419, 26221, 2914, 7284)
        actual = tuple(counts[k] for k in ("original", "retained", "train", "val", "test"))
        if actual != expected:
            print("Note: counts differ from the expected dataset counts; verify the source CSV.")
        print("Split audit:", root.resolve())
    return {**frames, "test_ids": test_ids}, run_id
