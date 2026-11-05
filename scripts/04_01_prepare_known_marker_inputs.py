#!/usr/bin/env python3
"""Prepare expression and CellTypist inputs for the known-marker assessment.

Run using:
    python scripts/04_01_prepare_known_marker_inputs.py

1. Load PBMC3k and apply the project's cell/gene QC.
2. Preserve all retained genes, save counts, normalize/log-transform.
3. Attach the current K=9 consensus labels by cell ID.
4. Save the reusable AnnData object.
5. Generate and save CellTypist reference predictions.

Marker expression is assessed in the next script using predefined markers.
"""
from __future__ import annotations

from pathlib import Path
import json
import re
import sys

import anndata as ad
import pandas as pd
import scanpy as sc
import celltypist
from celltypist import models

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import data_load as dl


ROOT = PROJECT_ROOT
BASE_DIR = PROJECT_ROOT / "thesis_notebooks_20261029"
CONSENSUS_DIR = BASE_DIR / "consensus_analysis"
OUT = BASE_DIR / "known_marker_assessment"
EXPRESSION_FILE = OUT / "pbmc3k_full_gene_log_normalized_with_consensus_labels.h5ad"
CELLTYPIST_FILE = OUT / "celltypist_predicted_labels.csv"

BIOLOGY_LABEL_FILE = CONSENSUS_DIR / "biology_consensus_labels_k9.csv"
NO_BIOLOGY_LABEL_FILE = CONSENSUS_DIR / "no_biology_consensus_labels_k9.csv"
EXPECTED_K = 9
CELLTYPIST_MODEL = "Immune_All_Low.pkl"
# Set True only if you explicitly want to regenerate predictions.
RERUN_CELLTYPIST = False


def fail(message: str) -> None:
    raise SystemExit(f"\nERROR: {message}\n")


def find_column(columns, candidates):
    normalized = {re.sub(r"[^a-z0-9]+", "", str(c).lower()): c for c in columns}
    for candidate in candidates:
        key = re.sub(r"[^a-z0-9]+", "", candidate.lower())
        if key in normalized:
            return normalized[key]
    return None


def read_consensus_labels(path: Path, partition_name: str, obs_names: pd.Index) -> pd.Series:
    frame = pd.read_csv(path)
    if frame.empty:
        fail(f"Consensus label file is empty: {path}")

    cell_col = find_column(
        frame.columns,
        ["cell_id", "cell", "barcode", "obs_name", "cell_name", "index", "Unnamed: 0"],
    )
    label_col = find_column(
        frame.columns,
        [
            f"{partition_name}_cluster", f"{partition_name}_consensus_label",
            f"{partition_name}_consensus_cluster", "consensus_label",
            "consensus_cluster", "cluster_label", "cluster", "label", "leiden",
            "predicted_cluster",
        ],
    )

    if cell_col is None:
        first = frame.columns[0]
        if frame[first].astype(str).isin(pd.Index(obs_names).astype(str)).mean() > 0.95:
            cell_col = first

    if label_col is None:
        candidates = []
        for col in frame.columns:
            if col == cell_col:
                continue
            values = frame[col].dropna().astype(str)
            if 1 < values.nunique() <= 30 and values.str.fullmatch(r"\d+(?:\.0)?").all():
                candidates.append(col)
        if len(candidates) == 1:
            label_col = candidates[0]

    if cell_col is None or label_col is None or cell_col == label_col:
        fail(
            f"Could not unambiguously identify cell-ID and cluster-label columns in {path}.\n"
            f"Columns found: {list(frame.columns)}"
        )

    labels = frame[[cell_col, label_col]].copy()
    labels.columns = ["cell_id", "cluster"]
    labels["cell_id"] = labels["cell_id"].astype(str)
    labels["cluster"] = labels["cluster"].astype(str).str.replace(r"\.0$", "", regex=True)
    if labels["cell_id"].duplicated().any():
        fail(f"Duplicate cell IDs in {path}")
    if labels["cluster"].isna().any() or labels["cluster"].str.lower().eq("nan").any():
        fail(f"Missing cluster labels in {path}")

    expected = pd.Index(obs_names.astype(str))
    actual = pd.Index(labels["cell_id"])
    if len(actual) != len(expected) or set(actual) != set(expected):
        fail(
            f"Cell IDs in {path.name} do not exactly match the QC-filtered expression data. "
            f"Labels={len(actual)}, expression cells={len(expected)}, "
            f"missing={len(set(expected) - set(actual))}, extra={len(set(actual) - set(expected))}. "
            "Confirm the label files correspond to the same QC-filtered PBMC3k cells."
        )

    series = labels.set_index("cell_id")["cluster"].reindex(expected)
    n_clusters = series.nunique()
    if n_clusters != EXPECTED_K:
        fail(f"{path.name} contains {n_clusters} clusters; expected K={EXPECTED_K}.")
    series.index = obs_names
    series.name = f"{partition_name}_cluster"
    print(f"Loaded {partition_name} labels: {len(series)} cells, K={n_clusters}")
    return series


def load_and_prepare_expression():
    """Use the existing project data loader and retain the full gene set."""
    adata = dl.load_pbmc3k()
    adata.var_names_make_unique()

    sc.pp.filter_cells(adata, min_genes=200)
    sc.pp.filter_genes(adata, min_cells=3)
    adata.var["mt"] = adata.var_names.str.startswith("MT-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True)
    adata = adata[
        (adata.obs["n_genes_by_counts"] > 200)
        & (adata.obs["n_genes_by_counts"] < 2500)
        & (adata.obs["pct_counts_mt"] < 5)
    ].copy()

    adata.obs_names = adata.obs_names.astype(str)
    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    return adata


def valid_saved_predictions(path: Path, cell_ids: pd.Index) -> bool:
    if not path.exists():
        return False
    try:
        saved = pd.read_csv(path, index_col=0)
        if "predicted_labels" not in saved.columns:
            return False
        saved.index = saved.index.astype(str)
        expected = pd.Index(cell_ids.astype(str))
        return saved.index.is_unique and len(saved.index) == len(expected) and set(saved.index) == set(expected)
    except Exception:
        return False


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # Check the two required label files once, before preparing the data.
    missing_labels = [path for path in [BIOLOGY_LABEL_FILE, NO_BIOLOGY_LABEL_FILE] if not path.exists()]
    if missing_labels:
        missing = "\n".join(f"- {path}" for path in missing_labels)
        fail(
            "Required consensus label file(s) not found:\n"
            f"{missing}\n"
            "Check that both K=9 CSV files are in thesis_notebooks_20261029/consensus_analysis."
        )

    print(f"Project root: {ROOT}")
    print(f"Output directory: {OUT}")

    adata = load_and_prepare_expression()
    print(f"QC-filtered expression: {adata.n_obs} cells × {adata.n_vars} genes")

    bio = read_consensus_labels(BIOLOGY_LABEL_FILE, "biology", adata.obs_names)
    no_bio = read_consensus_labels(NO_BIOLOGY_LABEL_FILE, "no_biology", adata.obs_names)
    adata.obs["biology_cluster"] = bio.astype("category")
    adata.obs["no_biology_cluster"] = no_bio.astype("category")

    adata.write_h5ad(EXPRESSION_FILE)
    validation = {
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "expected_k": EXPECTED_K,
        "biology_clusters": int(adata.obs["biology_cluster"].nunique()),
        "no_biology_clusters": int(adata.obs["no_biology_cluster"].nunique()),
        "cell_ids_aligned_by_id": True,
        "full_retained_gene_set": True,
        "normalization": "normalize_total(target_sum=1e4), then log1p",
        "raw_counts_layer_saved": "counts",
        "expression_file": str(EXPRESSION_FILE),
        "biology_label_file": str(BIOLOGY_LABEL_FILE),
        "no_biology_label_file": str(NO_BIOLOGY_LABEL_FILE),
    }
    (OUT / "input_preparation_validation.json").write_text(
        json.dumps(validation, indent=2) + "\n", encoding="utf-8"
    )

    should_reuse = valid_saved_predictions(CELLTYPIST_FILE, adata.obs_names) and not RERUN_CELLTYPIST
    if should_reuse:
        print(f"Reusing valid saved CellTypist predictions: {CELLTYPIST_FILE}")
        predictions = pd.read_csv(CELLTYPIST_FILE, index_col=0)
        predictions.index = predictions.index.astype(str)
        predictions = predictions.reindex(adata.obs_names.astype(str))
    else:
        print(f"Running CellTypist with model {CELLTYPIST_MODEL!r}...")
        models.download_models(model=CELLTYPIST_MODEL)
        result = celltypist.annotate(
            adata,
            model=CELLTYPIST_MODEL,
            majority_voting=False,
            mode="best match",
        )
        predicted = result.predicted_labels.copy()

        # CellTypist versions differ: predicted_labels may be a Series or
        # a DataFrame. Handle both without calling Series-only methods on a DataFrame.
        if isinstance(predicted, pd.Series):
            predictions = predicted.to_frame(name="predicted_labels")
        elif isinstance(predicted, pd.DataFrame):
            predictions = predicted.copy()
            if "predicted_labels" not in predictions.columns:
                if predictions.shape[1] == 1:
                    predictions.columns = ["predicted_labels"]
                else:
                    fail(
                        "Could not identify CellTypist's predicted-label column. "
                        f"Available columns: {predictions.columns.tolist()}"
                    )
        else:
            fail(
                "Unexpected CellTypist prediction format: "
                f"{type(predicted).__name__}"
            )

        # Preserve CellTypist's cell index when it matches the input; otherwise
        # align by input order only when the number of rows matches.
        predictions.index = predictions.index.astype(str)
        expected_ids = pd.Index(adata.obs_names.astype(str))
        if not predictions.index.is_unique:
            fail("CellTypist returned duplicate cell IDs.")
        if set(predictions.index) == set(expected_ids):
            predictions = predictions.reindex(expected_ids)
        elif len(predictions) == len(expected_ids):
            predictions.index = expected_ids
        else:
            fail(
                "CellTypist prediction rows do not match the input cells: "
                f"{len(predictions)} predictions for {len(expected_ids)} cells."
            )

        predictions = predictions[["predicted_labels"]]
        predictions.to_csv(CELLTYPIST_FILE, index=True, index_label="cell_id")

    # Ensure consistent cell-ID index and output schema after reuse or rerun.
    predictions.index = predictions.index.astype(str)
    if "predicted_labels" not in predictions.columns:
        fail(f"CellTypist output lacks 'predicted_labels': {CELLTYPIST_FILE}")
    predictions = predictions.reindex(adata.obs_names.astype(str))
    if predictions["predicted_labels"].isna().any():
        fail("CellTypist predictions contain missing cells after ID alignment.")
    predictions.to_csv(CELLTYPIST_FILE, index=True, index_label="cell_id")

    counts = (
        predictions["predicted_labels"].value_counts(dropna=False)
        .rename_axis("predicted_cell_type").reset_index(name="n_cells")
    )
    counts["fraction"] = counts["n_cells"] / adata.n_obs
    counts.to_csv(OUT / "celltypist_cell_type_counts.csv", index=False)

    combined = adata.obs[["biology_cluster", "no_biology_cluster"]].copy()
    combined["celltypist_prediction"] = predictions["predicted_labels"].to_numpy()
    combined.to_csv(OUT / "celltypist_vs_consensus_labels.csv", index_label="cell_id")

    for cluster_col in ["biology_cluster", "no_biology_cluster"]:
        pd.crosstab(combined[cluster_col], combined["celltypist_prediction"], margins=True).to_csv(
            OUT / f"{cluster_col}_vs_celltypist.csv"
        )

    split = combined.loc[combined["biology_cluster"].astype(str) == "2"]
    pd.crosstab(split["no_biology_cluster"], split["celltypist_prediction"], margins=True).to_csv(
        OUT / "biology_cluster2_split_vs_celltypist.csv"
    )

    print("\nMarker-assessment inputs prepared successfully.")
    print(f"AnnData: {EXPRESSION_FILE}")
    print(f"CellTypist predictions: {CELLTYPIST_FILE}")
    print(f"All outputs: {OUT}")
    print("Next: run scripts/04_02_known_marker_assessment.py")


if __name__ == "__main__":
    main()
