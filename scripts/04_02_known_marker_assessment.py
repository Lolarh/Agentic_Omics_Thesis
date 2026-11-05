#!/usr/bin/env python3
"""Known PBMC marker assessment for the K=9 consensus partitions.

This script does NOT rerun clustering, consensus construction, optimization, or
CellTypist prediction. It loads the existing log-normalized AnnData expression
matrix, the latest K=9 consensus label CSVs, and saved CellTypist predictions.

Run:
    python scripts/04_02_known_marker_assessment.py

Expected default inputs (created by 04_01_prepare_known_marker_inputs.py):
    thesis_notebooks_20261029/known_marker_assessment/
        pbmc3k_full_gene_log_normalized_with_consensus_labels.h5ad
        celltypist_predicted_labels.csv
    thesis_notebooks_20261029/consensus_analysis/
        biology_consensus_labels_k9.csv
        no_biology_consensus_labels_k9.csv

The consensus CSV loader tries to identify cell IDs and cluster labels from
common column/index names. If it cannot do so unambiguously, it stops with a
helpful error instead of silently falling back to possibly stale labels.
"""

from pathlib import Path
import re

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path.cwd()
OUT = ROOT / "thesis_notebooks_20261029" / "known_marker_assessment"
EXPRESSION_FILE = OUT / "pbmc3k_full_gene_log_normalized_with_consensus_labels.h5ad"
CELLTYPIST_FILE = OUT / "celltypist_predicted_labels.csv"
CONSENSUS_DIR = ROOT / "thesis_notebooks_20261029" / "consensus_analysis"
BIOLOGY_LABEL_FILE = CONSENSUS_DIR / "biology_consensus_labels_k9.csv"
NO_BIOLOGY_LABEL_FILE = CONSENSUS_DIR / "no_biology_consensus_labels_k9.csv"
EXPECTED_K = 9

MARKER_PANELS = {
    "T cells": ["CD3D", "CD3E"],
    "B cells": ["MS4A1", "CD79A", "CD74"],
    "NK/cytotoxic cells": ["NKG7", "GNLY", "PRF1"],
    "Monocytes": ["LYZ", "LST1", "S100A8", "S100A9"],
    "Dendritic cells": ["FCER1A", "CD1C"],
    "Platelet-associated": ["PPBP", "PF4"],
}


def fail(message):
    raise SystemExit(f"\nERROR: {message}\n")


def find_column(columns, candidates):
    """Return a matching column by normalized exact name, if any."""
    normalized = {re.sub(r"[^a-z0-9]+", "", str(c).lower()): c for c in columns}
    for candidate in candidates:
        key = re.sub(r"[^a-z0-9]+", "", candidate.lower())
        if key in normalized:
            return normalized[key]
    return None


def read_consensus_labels(path, partition_name, adata_obs_names):
    """Load a cell-indexed consensus partition without guessing silently."""
    frame = pd.read_csv(path)
    if frame.empty:
        fail(f"Consensus label file is empty: {path}")

    # Cell IDs may be a named column or the first column (often an exported index).
    cell_col = find_column(
        frame.columns,
        ["cell_id", "cell", "barcode", "obs_name", "cell_name", "index", "Unnamed: 0"],
    )
    label_col = find_column(
        frame.columns,
        [
            f"{partition_name}_cluster", f"{partition_name}_consensus_label",
            f"{partition_name}_consensus_cluster", "consensus_label", "consensus_cluster",
            "cluster_label", "cluster", "label", "leiden", "predicted_cluster",
        ],
    )

    # If labels have an explicit partition-specific name not caught above, accept
    # a single non-cell-ID column that looks like a cluster label.
    if cell_col is None:
        first = frame.columns[0]
        first_values = frame[first].astype(str)
        if first_values.isin(pd.Index(adata_obs_names).astype(str)).mean() > 0.95:
            cell_col = first
    if label_col is None:
        non_cell_cols = [c for c in frame.columns if c != cell_col]
        candidates = []
        for col in non_cell_cols:
            values = frame[col].dropna().astype(str)
            if 1 < values.nunique() <= 30 and values.str.fullmatch(r"\d+(?:\.0)?").all():
                candidates.append(col)
        if len(candidates) == 1:
            label_col = candidates[0]

    if cell_col is None or label_col is None or cell_col == label_col:
        fail(
            f"Could not unambiguously identify cell-ID and cluster-label columns in {path}.\n"
            f"Columns found: {list(frame.columns)}\n"
            "Edit read_consensus_labels() to specify the correct column names."
        )

    labels = frame[[cell_col, label_col]].copy()
    labels.columns = ["cell_id", "cluster"]
    labels["cell_id"] = labels["cell_id"].astype(str)
    labels["cluster"] = labels["cluster"].astype(str).str.replace(r"\.0$", "", regex=True)
    if labels["cell_id"].duplicated().any():
        fail(f"Duplicate cell IDs in {path}")
    if labels["cluster"].isna().any() or (labels["cluster"].str.lower() == "nan").any():
        fail(f"Missing cluster labels in {path}")

    expected_ids = pd.Index(adata_obs_names.astype(str))
    actual_ids = pd.Index(labels["cell_id"])
    if len(actual_ids) != len(expected_ids) or set(actual_ids) != set(expected_ids):
        missing = len(set(expected_ids) - set(actual_ids))
        extra = len(set(actual_ids) - set(expected_ids))
        fail(
            f"Cell IDs in {path.name} do not exactly match the expression AnnData. "
            f"Missing cells: {missing}; extra cells: {extra}; labels: {len(actual_ids)}; "
            f"AnnData: {len(expected_ids)}."
        )

    series = labels.set_index("cell_id")["cluster"].reindex(expected_ids)
    n_clusters = series.nunique()
    if n_clusters != EXPECTED_K:
        fail(
            f"{partition_name} consensus file has {n_clusters} clusters, expected K={EXPECTED_K}. "
            "Check that the correct K=9 consensus CSV was selected."
        )
    series.index = adata_obs_names
    series.name = f"{partition_name}_cluster"
    print(f"Loaded {partition_name} labels: {len(series)} cells, {n_clusters} clusters from {path.name}")
    return series


def broad_group(label):
    """Map fine CellTypist labels to cautious broad reference categories."""
    s = str(label).lower().replace("_", " ")
    if "megakaryocyte" in s or "platelet" in s:
        return "Platelet-associated"
    if "dendritic" in s or s.strip() in {"dc", "dc1", "dc2", "dc3", "pdc"}:
        return "Dendritic cells"
    if any(x in s for x in ["monocyte", "mono-mac", "myelocyte", "macrophage", "mnp"]):
        return "Monocytes/myeloid"
    if "b cell" in s or "plasma cell" in s:
        return "B cells"
    # Check T/NK-associated terms before generic "nk" so NKT isn't mis-binned.
    if any(x in s for x in ["nkt", "t cell", "treg", "mait", "thymocyte", "gamma-delta", "helper", "trm", "tem/"]):
        return "T/NK-associated"
    if "nk" in s or "cytotoxic" in s:
        return "NK/cytotoxic cells"
    return "Other/ambiguous"


def expression_vector(matrix, mask, gene_index):
    values = matrix[mask, gene_index]
    if sparse.issparse(values):
        values = values.toarray()
    return np.asarray(values).ravel()


def main():
    # Check the four required inputs once, before loading them.
    required_files = [
        EXPRESSION_FILE,
        CELLTYPIST_FILE,
        BIOLOGY_LABEL_FILE,
        NO_BIOLOGY_LABEL_FILE,
    ]
    missing_files = [path for path in required_files if not path.is_file()]
    if missing_files:
        fail(
            "These required input files were not found:\n"
            + "\n".join(f"- {path}" for path in missing_files)
            + "\n\nRun this script from the project root and check the paths in the Configuration section."
        )

    adata = ad.read_h5ad(EXPRESSION_FILE)
    if not adata.obs_names.is_unique:
        fail("AnnData cell IDs are not unique.")
    print(f"Expression AnnData: {adata.n_obs} cells × {adata.n_vars} genes")
    if sparse.issparse(adata.X):
        print(f"Saved X expression range: {float(adata.X.min())} to {float(adata.X.max())}")
    else:
        print(f"Saved X expression range: {float(np.nanmin(adata.X))} to {float(np.nanmax(adata.X))}")

    # Load the latest K=9 labels from Script 03 outputs, then attach them by cell ID.
    bio = read_consensus_labels(BIOLOGY_LABEL_FILE, "biology", adata.obs_names)
    no_bio = read_consensus_labels(NO_BIOLOGY_LABEL_FILE, "no_biology", adata.obs_names)
    adata.obs["biology_cluster"] = bio.astype("category")
    adata.obs["no_biology_cluster"] = no_bio.astype("category")

    # Load saved CellTypist predictions only; do not rerun CellTypist.
    pred = pd.read_csv(CELLTYPIST_FILE, index_col=0)
    if "predicted_labels" not in pred.columns:
        fail(f"CellTypist CSV must contain a 'predicted_labels' column: {CELLTYPIST_FILE}")
    pred.index = pred.index.astype(str)
    if not pred.index.is_unique:
        fail("CellTypist prediction cell IDs are not unique.")
    if set(pred.index) != set(adata.obs_names.astype(str)):
        fail("CellTypist prediction cell IDs do not exactly match AnnData cell IDs.")
    pred = pred.reindex(adata.obs_names.astype(str))
    pred.index = adata.obs_names
    pred_labels = pred["predicted_labels"].astype(str)

    marker_genes = list(dict.fromkeys(g for group in MARKER_PANELS.values() for g in group))
    present_genes = [g for g in marker_genes if g in adata.var_names]
    missing_genes = sorted(set(marker_genes) - set(adata.var_names))
    if not present_genes:
        fail("None of the predefined marker genes were found in adata.var_names.")
    gene_index = {g: adata.var_names.get_loc(g) for g in present_genes}
    matrix = adata.X.tocsr() if sparse.issparse(adata.X) else np.asarray(adata.X)

    marker_rows, reference_rows = [], []
    partition_cols = {"biology": "biology_cluster", "no_biology": "no_biology_cluster"}
    sort_key = lambda value: (0, int(value)) if str(value).isdigit() else (1, str(value))

    for partition, col in partition_cols.items():
        clusters = adata.obs[col].astype(str)
        for cluster in sorted(clusters.unique(), key=sort_key):
            mask = clusters.to_numpy() == cluster
            ids = adata.obs_names[mask]
            n_cells = int(mask.sum())
            labels = pred_labels.loc[ids]
            fine_counts = labels.value_counts()
            broad_counts = labels.map(broad_group).value_counts()
            top_fine, fine_n = str(fine_counts.index[0]), int(fine_counts.iloc[0])
            top_broad, broad_n = str(broad_counts.index[0]), int(broad_counts.iloc[0])
            reference_rows.append({
                "partition": partition, "cluster": cluster, "n_cells": n_cells,
                "top_celltypist_prediction": top_fine, "top_prediction_n": fine_n,
                "top_prediction_fraction": fine_n / n_cells,
                "dominant_broad_reference_group": top_broad,
                "broad_group_fraction": broad_n / n_cells,
            })

            means = {}
            for gene in present_genes:
                values = expression_vector(matrix, mask, gene_index[gene])
                mean_expr = float(np.mean(values))
                fraction = float(np.mean(values > 0))
                means[gene] = mean_expr
                marker_rows.append({
                    "partition": partition, "cluster": cluster, "n_cells": n_cells,
                    "gene": gene, "mean_expression_in_saved_X": mean_expr,
                    "fraction_expressing": fraction,
                })


    marker_df = pd.DataFrame(marker_rows)
    reference_df = pd.DataFrame(reference_rows)
    marker_df.to_csv(OUT / "marker_expression_summary.csv", index=False)
    reference_df.to_csv(OUT / "reference_annotation_summary.csv", index=False)

    # Simple evidence table: one row per marker gene per cluster, with the
    # corresponding CellTypist summary repeated for easy side-by-side review.
    combined_df = marker_df.merge(
        reference_df,
        on=["partition", "cluster", "n_cells"],
        how="left",
        validate="many_to_one",
    )
    combined_df.to_csv(OUT / "cluster_annotation_table.csv", index=False)

    # Comparative dot plot: same genes and scale for both partitions.
    plot_df = marker_df.copy()
    cluster_order = []
    for partition, col in partition_cols.items():
        for cluster in sorted(adata.obs[col].astype(str).unique(), key=sort_key):
            cluster_order.append((partition, cluster))
    y_lookup = {key: idx for idx, key in enumerate(cluster_order)}
    x_lookup = {gene: idx for idx, gene in enumerate(present_genes)}
    plot_df["x"] = plot_df["gene"].map(x_lookup)
    plot_df["y"] = [y_lookup[(p, c)] for p, c in zip(plot_df["partition"], plot_df["cluster"])]
    vmax = max(float(plot_df["mean_expression_in_saved_X"].max()), 1e-9)
    fig, ax = plt.subplots(figsize=(13, max(6, len(cluster_order) * 0.38)))
    scatter = ax.scatter(
        plot_df["x"], plot_df["y"],
        s=18 + 220 * plot_df["fraction_expressing"].clip(0, 1),
        c=plot_df["mean_expression_in_saved_X"], cmap="viridis", vmin=0, vmax=vmax,
        edgecolors="none",
    )
    ax.set_xticks(range(len(present_genes)))
    ax.set_xticklabels(present_genes, rotation=45, ha="right")
    ax.set_yticks(range(len(cluster_order)))
    ax.set_yticklabels([f"{p} · cluster {c}" for p, c in cluster_order])
    ax.invert_yaxis()
    ax.set_xlabel("Predefined PBMC marker genes")
    ax.set_ylabel("Consensus partition and cluster")
    ax.set_title("Known-marker expression across K=9 consensus partitions")
    fig.colorbar(scatter, ax=ax, label="Mean expression in saved X")
    # ax.text(1, -0.09, "Dot size = fraction expressing; colour = mean expression.", transform=ax.transAxes, ha="right", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "consensus_marker_dotplot.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Report the actual input files, validation checks, and interpretation limits.
    report = f"""# Known-marker assessment of K=9 consensus partitions

## Scope
This phase compares predefined PBMC marker expression across the biology-informed and no-biology
K=9 consensus partitions. It does not rerun clustering, consensus construction, agent optimization,
or CellTypist prediction. Saved CellTypist predictions are used as reference evidence only.

## Inputs and validation
- Expression AnnData: `{EXPRESSION_FILE}`
- Biology-informed labels: `{BIOLOGY_LABEL_FILE}`
- No-biology labels: `{NO_BIOLOGY_LABEL_FILE}`
- Saved CellTypist predictions: `{CELLTYPIST_FILE}`
- Cells: {adata.n_obs}; genes in AnnData: {adata.n_vars}
- Unique cell IDs: validated; both consensus label files and CellTypist predictions match AnnData cell IDs.
- Number of clusters: biology = {adata.obs['biology_cluster'].nunique()}; no-biology = {adata.obs['no_biology_cluster'].nunique()} (expected K={EXPECTED_K}).
- Marker genes included: {', '.join(present_genes)}
- Marker genes absent and omitted: {', '.join(missing_genes) if missing_genes else 'none'}
- Expression statistics use the saved `adata.X`; interpret them according to the preprocessing used to create the H5AD.

## Outputs
- `marker_expression_summary.csv`: mean expression and fraction expressing each predefined marker per cluster.
- `reference_annotation_summary.csv`: dominant CellTypist fine labels and broad-group fractions per cluster.
- `cluster_annotation_table.csv`: one row per marker gene per cluster, combining individual marker-expression measurements with that cluster's CellTypist reference summary. It contains 288 rows when all 16 markers are present across two K=9 partitions.
- `consensus_marker_dotplot.png`: comparative plot for both partitions.
- `known_marker_assessment_summary.md`: this report.

## Interpretation limits
Marker-panel scores are descriptive means, not probabilities or a validated classifier. Panels contain
different numbers of genes, and this script does not test marker specificity or perform differential
expression testing. Treat candidate labels as prompts for interpretation, not definitive cell identities.
Cluster IDs are arbitrary and need not match between partitions. CellTypist predictions are reference-based,
not ground truth. Since expression markers come from the same dataset used for clustering, this analysis
supports biological interpretation but is not independent validation and cannot alone establish that one
partition is superior.
"""
    (OUT / "known_marker_assessment_summary.md").write_text(report, encoding="utf-8")

    print("\nKnown-marker assessment completed.")
    print(f"Outputs saved to: {OUT}")
    print(f"Marker genes used: {present_genes}")
    print(f"Marker genes omitted: {missing_genes}")
    print(f"Marker-summary rows: {len(marker_df)} (expected {2 * EXPECTED_K * len(present_genes)} when all markers are present)")
    print(f"Reference-summary rows: {len(reference_df)} (expected {2 * EXPECTED_K} for two K={EXPECTED_K} partitions)")
    print(f"Combined marker + CellTypist rows: {len(combined_df)}")
    print("No automatic marker-panel selection or marker-panel score is calculated.")


if __name__ == "__main__":
    main()
