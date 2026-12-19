"""Train-only cross-label lexical similarity audit using the original D2 settings."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

THRESHOLDS = (0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99)


def audit_cosine_similarity(train, run_id, fields=("title", "text"), top_k=3, batch_size=256):
    """Reproduce the original D2 comparison separately for each requested field.

    Fit on all training rows; exclude blank fields only from neighbor queries.
    Keep the existing output schema for the MetaModel notebooks. No rows are
    removed from the model dataset and no validation or test data are used.
    """
    import matplotlib.pyplot as plt

    required = {"row_id", "label", "title", "text"}
    if not required.issubset(train.columns) or not train.row_id.is_unique:
        raise ValueError("Training data must have unique row IDs and the required columns.")
    if set(train.label) != {0, 1} or top_k < 1 or batch_size < 1:
        raise ValueError("Both labels and positive top_k/batch_size are required.")
    if not fields or not set(fields).issubset({"title", "text"}):
        raise ValueError("Fields must be title and/or text.")
    folder = Path("metamodel_runs") / str(run_id) / "eda" / "cosine_similarity"
    folder.mkdir(parents=True, exist_ok=True)
    data = train.reset_index(drop=True).copy()
    for field in ("title", "text"):
        data[field] = data[field].fillna("").astype(str)
    all_summaries = []
    field_counts = {}
    columns = ["fake_row_id", "real_row_id", "rank", "cosine_similarity", "fake_title", "real_title", "fake_label", "real_label"]
    body_lookup = data.set_index("row_id")["text"]
    for field in fields:
        # Original D2: all vocabulary terms, no stop-word filtering, linear TF.
        values = data[field]
        fake = data[(data.label == 0) & values.str.strip().ne("")].reset_index(drop=True)
        real = data[(data.label == 1) & values.str.strip().ne("")].reset_index(drop=True)
        k = min(top_k, len(real))
        field_counts[field] = {"fake_rows": len(fake), "real_rows": len(real), "effective_top_k": k}
        print(f"Cosine similarity audit: {field} ({len(fake):,} fake x {len(real):,} real)")
        batches = []
        if len(fake) and k:
            vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, dtype=np.float32)
            # Keep even blank documents in the fit, as in the original D2 cell.
            vectorizer.fit(values)
            X_fake = vectorizer.transform(fake[field])
            X_real = vectorizer.transform(real[field])
            neighbors = NearestNeighbors(n_neighbors=k, metric="cosine", algorithm="brute", n_jobs=-1)
            neighbors.fit(X_real)
            for start in range(0, len(fake), batch_size):
                distances, indices = neighbors.kneighbors(X_fake[start:start + batch_size])
                fake_batch = fake.iloc[start:start + batch_size]
                real_batch = real.iloc[indices.flatten()]
                batches.append(pd.DataFrame({
                    "fake_row_id": np.repeat(fake_batch.row_id.to_numpy(), k),
                    "real_row_id": real_batch.row_id.to_numpy(),
                    "rank": np.tile(np.arange(1, k + 1), len(fake_batch)),
                    "cosine_similarity": np.clip(1 - distances.flatten(), 0, 1),
                    "fake_title": np.repeat(fake_batch.title.to_numpy(), k),
                    "real_title": real_batch.title.to_numpy(),
                    "fake_label": 0, "real_label": 1,
                }))
        # Retain zero-score neighbors as in D2; only threshold-positive pairs are review candidates.
        pairs = (pd.concat(batches, ignore_index=True) if batches else pd.DataFrame(columns=columns))
        pairs = pairs[columns].sort_values("cosine_similarity", ascending=False).reset_index(drop=True)
        pairs.to_csv(folder / f"{field}_top_pairs.csv", index=False)
        candidates = pairs[pairs.cosine_similarity >= THRESHOLDS[0]].copy()
        candidates["fake_text"] = candidates.fake_row_id.map(body_lookup)
        candidates["real_text"] = candidates.real_row_id.map(body_lookup)
        candidates.to_csv(folder / f"{field}_review_candidates.csv", index=False)
        field_summary = []
        for threshold in THRESHOLDS:
            matches = pairs[pairs.cosine_similarity >= threshold]
            field_summary.append({"field": field, "threshold": threshold, "pairs": len(matches),
                                  "unique_fake": matches.fake_row_id.nunique(),
                                  "unique_real": matches.real_row_id.nunique()})
        all_summaries.extend(field_summary)
        # Preserve the original D2 per-field threshold and maximum-neighbor plots.
        stats = pd.DataFrame(field_summary)
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.bar(stats.threshold.astype(str), stats.pairs, color="steelblue", edgecolor="black")
        ax.set_title(f"D2 — Cross-Label TF-IDF Similarity ({field})")
        ax.set_xlabel("Minimum Cosine Similarity Threshold")
        ax.set_ylabel("Number of Fake–Real News Pairs")
        ax.bar_label(ax.containers[0], padding=4)
        ax.grid(axis="y", alpha=0.3)
        ax.margins(y=0.15)
        fig.tight_layout()
        fig.savefig(folder / f"threshold_counts_{field}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        best_matches = pairs.groupby("fake_row_id")["cosine_similarity"].max()
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.hist(best_matches.to_numpy(dtype=float), bins=50, range=(0, 1), color="steelblue", edgecolor="black")
        if len(best_matches):
            ax.axvline(best_matches.mean(), color="red", linestyle="--", label=f"Mean: {best_matches.mean():.3f}")
            ax.axvline(best_matches.median(), color="green", linestyle="--", label=f"Median: {best_matches.median():.3f}")
            ax.legend()
        ax.set_title(f"Highest Cross-Label Similarity per Fake News ({field})")
        ax.set_xlabel("Cosine Similarity to Closest Real News")
        ax.set_ylabel("Number of Fake News")
        ax.set_xlim(0, 1)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(folder / f"similarity_distribution_{field}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Retrieved pairs: {len(pairs):,}; review candidates: {len(candidates):,}")
    summary = pd.DataFrame(all_summaries)
    summary.to_csv(folder / "threshold_summary.csv", index=False)
    (folder / "audit_config.json").write_text(json.dumps({
        "run_id": str(run_id), "scope": "train_only", "fields": list(fields),
        "top_k": top_k, "batch_size": batch_size, "thresholds": list(THRESHOLDS),
        "ngram_range": [1, 2], "lowercase": True, "min_df": 1, "max_df": 1.0,
        "stop_words": None, "sublinear_tf": False, "dtype": "float32", "norm": "l2",
        "use_idf": True, "smooth_idf": True, "train_rows": len(data),
        "fake_rows": int((data.label == 0).sum()), "real_rows": int((data.label == 1).sum()),
        "field_counts": field_counts, "blank_query_exclusion": True,
        "fit_includes_blank_rows": True, "method": "original D2 lexical TF-IDF; brute-force cosine NearestNeighbors; includes zero-score matches"
    }, indent=2), encoding="utf-8")
    print("Cosine audit outputs:", folder.resolve())
    return folder, summary
