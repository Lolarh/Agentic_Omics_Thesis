#!/usr/bin/env python3
"""Build and compare biology-informed and no-biology consensus partitions.

The script reuses saved selected partitions; it does not rerun the agent or Leiden.

saves output to thesis_notebooks_20261029/consensus_analysis
Run with: scripts/python 03_consensus_analysis.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

# Project folders: update these only if you move the project or experiment folders.
PROJECT_DIR = Path("/Users/lola/Desktop/Agentic_Thesis_copy")
EXPERIMENTS_DIR = PROJECT_DIR / "experiments"
RESULTS_DIR = PROJECT_DIR / "thesis_notebooks_20261029"
OUTPUT_DIR = RESULTS_DIR / "consensus_analysis"

BIOLOGY_EXPERIMENT = "llm_seed42_agent_repeatability_20261023_091907_614382"
NO_BIOLOGY_EXPERIMENT = "llm_seed42_agent_repeatability_20261022_165932_939106"
INVENTORY_PATH = RESULTS_DIR / "final_selected_partition_inventory" / "selected_partition_file_inventory.csv"

CONSENSUS_K = 9
EXPECTED_RUNS = 10
K_MIN = 5
K_MAX = 10

CONDITIONS = ("biology", "no_biology")

def resolve_npy(filename: str, condition: str, experiment_dir: Path) -> Path:
    """Find a saved labels/cell-ID file listed in the inventory."""
    path = Path(str(filename)).expanduser()

    # Inventory paths are usually absolute. If so, use them directly.
    if path.is_absolute() and path.is_file():
        return path

    # Otherwise, try the path relative to this condition's experiment folder.
    candidate = experiment_dir / path
    if candidate.is_file():
        return candidate

    # Some inventory entries contain only the filename, nested in a run folder.
    matches = list(experiment_dir.rglob(path.name))
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise FileNotFoundError(
            f"Cannot find {path.name!r} for {condition}. Checked {experiment_dir}."
        )
    raise ValueError(
        f"Found multiple files named {path.name!r} under {experiment_dir}. "
        "Please check the inventory entry so the script does not choose the wrong file."
    )

def load_partitions(inventory_path: Path, experiment_dirs: dict[str, Path],
                    expected_runs: int) -> tuple[dict[str, list[dict]], np.ndarray]:
    if not inventory_path.is_file():
        raise FileNotFoundError(f"Missing selected-partition inventory: {inventory_path}")
    inventory = pd.read_csv(inventory_path)
    required = {
        "condition", "run_index", "selected_iteration", "n_cells",
        "n_clusters", "labels_file", "cell_ids_file",
    }
    missing = required - set(inventory.columns)
    if missing:
        raise ValueError(f"Inventory is missing required columns: {sorted(missing)}")

    unexpected = set(inventory["condition"].dropna().unique()) - set(CONDITIONS)
    if unexpected:
        raise ValueError(f"Unexpected condition labels in inventory: {sorted(unexpected)}")

    partitions: dict[str, list[dict]] = {c: [] for c in CONDITIONS}
    counts = inventory.groupby("condition").size().to_dict()
    for condition in CONDITIONS:
        actual = int(counts.get(condition, 0))
        if actual != expected_runs:
            raise ValueError(
                f"Expected {expected_runs} {condition} runs in inventory, found {actual}."
            )

    for row in inventory.sort_values(["condition", "run_index"]).itertuples(index=False):
        condition = row.condition
        label_path = resolve_npy(row.labels_file, condition, experiment_dirs[condition])
        ids_path = resolve_npy(row.cell_ids_file, condition, experiment_dirs[condition])
        labels = np.asarray(np.load(label_path, allow_pickle=True)).reshape(-1)
        cell_ids = np.asarray(np.load(ids_path, allow_pickle=True)).reshape(-1).astype(str)
        if len(labels) != len(cell_ids):
            raise ValueError(f"Label/cell-ID length mismatch: {condition} run {row.run_index}.")
        if len(labels) != int(row.n_cells):
            raise ValueError(f"Inventory cell count mismatch: {condition} run {row.run_index}.")
        if len(set(cell_ids)) != len(cell_ids):
            raise ValueError(f"Duplicate cell IDs: {condition} run {row.run_index}.")
        partitions[condition].append({
            "run_index": int(row.run_index),
            "selected_iteration": int(row.selected_iteration),
            "labels": labels,
            "cell_ids": cell_ids,
            "labels_path": str(label_path),
            "cell_ids_path": str(ids_path),
        })

    # Align every partition to the first biology run by cell ID, never by assumed row order.
    reference_ids = partitions["biology"][0]["cell_ids"]
    reference_set = set(reference_ids)
    for condition in CONDITIONS:
        for run in partitions[condition]:
            ids = run["cell_ids"]
            if set(ids) != reference_set:
                raise ValueError(
                    f"Cell ID set differs in {condition} run {run['run_index']}."
                )
            lookup = {cid: i for i, cid in enumerate(ids)}
            order = np.asarray([lookup[cid] for cid in reference_ids], dtype=int)
            run["labels"] = run["labels"][order]
            run["cell_ids"] = ids[order]

    print("Loaded selected partitions:")
    for condition in CONDITIONS:
        print(f"  {condition}: {len(partitions[condition])} runs; {len(reference_ids)} cells")
        print(f"    selected iterations: {[r['selected_iteration'] for r in partitions[condition]]}")
    print(f"Validation passed: all {2 * expected_runs} partitions contain the same cells in the same order.")
    return partitions, reference_ids


def make_coassociation(runs: list[dict]) -> np.ndarray:
    labels_matrix = np.vstack([run["labels"] for run in runs])
    n_runs, n_cells = labels_matrix.shape
    coassoc = np.zeros((n_cells, n_cells), dtype=np.float32)
    for labels in labels_matrix:
        coassoc += (labels[:, None] == labels[None, :]).astype(np.float32)
    coassoc /= n_runs
    np.fill_diagonal(coassoc, 1.0)
    return coassoc


def cluster_from_coassociation(coassoc: np.ndarray, k: int) -> np.ndarray:
    n_cells = coassoc.shape[0]
    if not 2 <= k < n_cells:
        raise ValueError(f"K must be between 2 and {n_cells - 1}; got {k}.")
    distance = 1.0 - coassoc
    np.fill_diagonal(distance, 0.0)
    # sklearn renamed affinity= to metric=; support both API versions.
    try:
        model = AgglomerativeClustering(n_clusters=k, metric="precomputed", linkage="average")
    except TypeError:
        model = AgglomerativeClustering(n_clusters=k, affinity="precomputed", linkage="average")
    return model.fit_predict(distance)


def save_cluster_sizes(labels: np.ndarray, condition: str, out_dir: Path, k: int) -> pd.DataFrame:
    counts = pd.Series(labels, name="consensus_cluster").value_counts().sort_index()
    table = counts.rename("n_cells").reset_index()
    table.insert(0, "condition", condition)
    table.to_csv(out_dir / f"{condition}_consensus_cluster_sizes_k{k}.csv", index=False)
    return table


def main() -> None:
    experiment_dirs = {
        "biology": EXPERIMENTS_DIR / BIOLOGY_EXPERIMENT,
        "no_biology": EXPERIMENTS_DIR / NO_BIOLOGY_EXPERIMENT,
    }

    # Basic checks give a clear error if a folder or input file is missing.
    for condition, folder in experiment_dirs.items():
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing {condition} experiment folder: {folder}")
    if not INVENTORY_PATH.is_file():
        raise FileNotFoundError(f"Missing selected-partition inventory: {INVENTORY_PATH}")
    if K_MIN > K_MAX or not K_MIN <= CONSENSUS_K <= K_MAX:
        raise ValueError("Check CONSENSUS_K, K_MIN and K_MAX at the top of the script.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Input inventory:", INVENTORY_PATH)
    print("Output folder:", OUTPUT_DIR)
    print("Primary consensus K:", CONSENSUS_K)

    partitions, cell_ids = load_partitions(INVENTORY_PATH, experiment_dirs, EXPECTED_RUNS)
    consensus: dict[str, np.ndarray] = {}
    coassociation: dict[str, np.ndarray] = {}
    cluster_size_tables = []

    for condition in CONDITIONS:
        coassoc = make_coassociation(partitions[condition])
        labels = cluster_from_coassociation(coassoc, CONSENSUS_K)
        coassociation[condition] = coassoc
        consensus[condition] = labels
        np.save(OUTPUT_DIR / f"{condition}_coassociation.npy", coassoc)
        np.save(OUTPUT_DIR / f"{condition}_consensus_labels_k{CONSENSUS_K}.npy", labels)
        pd.DataFrame({"cell_id": cell_ids, "consensus_cluster": labels}).to_csv(
            OUTPUT_DIR / f"{condition}_consensus_labels_k{CONSENSUS_K}.csv", index=False
        )
        cluster_size_tables.append(save_cluster_sizes(labels, condition, OUTPUT_DIR, CONSENSUS_K))
        print(f"{condition}: {len(np.unique(labels))} consensus clusters; matrix {coassoc.shape}")

    # Co-association heatmaps.
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    im = None
    for ax, (condition, title) in zip(axes, [
        ("biology", "Biology-informed"), ("no_biology", "No-biology")
    ]):
        labels = consensus[condition]
        order = np.argsort(labels, kind="stable")
        matrix = coassociation[condition][np.ix_(order, order)]
        im = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis", aspect="equal",
                       interpolation="nearest")
        ax.set_title(title)
        ax.set_xlabel("Cells (ordered by consensus cluster)")
        ax.set_ylabel("Cells (ordered by consensus cluster)")
        ticks = np.linspace(0, len(order) - 1, 6, dtype=int)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
    fig.subplots_adjust(left=0.07, right=0.89, bottom=0.12, top=0.86, wspace=0.22)
    cax = fig.add_axes([0.92, 0.16, 0.018, 0.65])
    fig.colorbar(im, cax=cax).set_label("Fraction of runs in which cells co-clustered")
    fig.suptitle(f"Cell Co-association Heatmaps (K = {CONSENSUS_K})")
    fig.savefig(OUTPUT_DIR / f"coassociation_heatmaps_k{CONSENSUS_K}.png",
                dpi=250, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Cross-condition partition comparison and cluster overlap.
    bio_labels, no_labels = consensus["biology"], consensus["no_biology"]
    comparison = pd.DataFrame([{
        "n_cells": len(cell_ids),
        "biology_consensus_k": len(np.unique(bio_labels)),
        "no_biology_consensus_k": len(np.unique(no_labels)),
        "cross_condition_ari": adjusted_rand_score(bio_labels, no_labels),
        "cross_condition_nmi": normalized_mutual_info_score(bio_labels, no_labels),
    }])
    comparison.to_csv(OUTPUT_DIR / f"cross_condition_consensus_comparison_k{CONSENSUS_K}.csv", index=False)

    cross_tab = pd.crosstab(
        pd.Series(bio_labels, name="biology_cluster"),
        pd.Series(no_labels, name="no_biology_cluster"),
    )
    cross_tab.to_csv(OUTPUT_DIR / f"consensus_cross_tab_k{CONSENSUS_K}.csv")
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cross_tab.values, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(cross_tab.shape[1]), cross_tab.columns)
    ax.set_yticks(range(cross_tab.shape[0]), cross_tab.index)
    ax.set_xlabel("No-biology consensus cluster")
    ax.set_ylabel("Biology-informed consensus cluster")
    ax.set_title("Cell overlap between consensus partitions")
    fig.colorbar(im, ax=ax, label="Number of cells")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"consensus_overlap_k{CONSENSUS_K}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Cell-level membership differences after optimal one-to-one label alignment.
    membership = pd.DataFrame({
        "cell_id": cell_ids,
        "biology_cluster": bio_labels,
        "no_biology_cluster": no_labels,
    })
    cross_tab_cells = pd.crosstab(membership["biology_cluster"], membership["no_biology_cluster"])
    cross_tab_fraction = cross_tab_cells.div(cross_tab_cells.sum(axis=1), axis=0)
    cross_tab_cells.to_csv(OUTPUT_DIR / f"consensus_cell_overlap_counts_k{CONSENSUS_K}.csv")
    cross_tab_fraction.to_csv(OUTPUT_DIR / f"consensus_cell_overlap_row_fractions_k{CONSENSUS_K}.csv")

    row_idx, col_idx = linear_sum_assignment(-cross_tab_cells.to_numpy())
    no_to_bio = {cross_tab_cells.columns[j]: cross_tab_cells.index[i] for i, j in zip(row_idx, col_idx)}
    membership["no_biology_cluster_aligned"] = membership["no_biology_cluster"].map(no_to_bio)
    membership["differs_after_best_label_alignment"] = (
        membership["biology_cluster"] != membership["no_biology_cluster_aligned"]
    )
    membership.to_csv(OUTPUT_DIR / f"consensus_cell_membership_comparison_k{CONSENSUS_K}.csv", index=False)
    changed = membership[membership["differs_after_best_label_alignment"]]
    changed.to_csv(OUTPUT_DIR / f"consensus_cells_differing_after_alignment_k{CONSENSUS_K}.csv", index=False)

    correspondence_rows = []
    for bio_cluster in cross_tab_cells.index:
        row = cross_tab_cells.loc[bio_cluster]
        best_no_cluster = row.idxmax()
        cluster_size = int(row.sum())
        overlap = int(row[best_no_cluster])
        correspondence_rows.append({
            "biology_cluster": int(bio_cluster),
            "biology_cluster_size": cluster_size,
            "best_matching_no_biology_cluster": int(best_no_cluster),
            "overlap_cells": overlap,
            "fraction_of_biology_cluster_matched": overlap / cluster_size if cluster_size else np.nan,
        })
    correspondence = pd.DataFrame(correspondence_rows).sort_values("biology_cluster_size", ascending=False)
    correspondence.to_csv(OUTPUT_DIR / f"consensus_best_cluster_correspondence_k{CONSENSUS_K}.csv", index=False)
    overlap_long = cross_tab_cells.stack().rename("overlap_cells").reset_index()
    overlap_long.columns = ["biology_cluster", "no_biology_cluster", "overlap_cells"]
    overlap_long = overlap_long.sort_values("overlap_cells", ascending=False)
    overlap_long.to_csv(OUTPUT_DIR / f"consensus_cluster_overlap_long_k{CONSENSUS_K}.csv", index=False)

    # Sensitivity to fixed K: reuse each co-association matrix.
    sensitivity_rows = []
    for k in range(K_MIN, K_MAX + 1):
        labels_b = consensus["biology"] if k == CONSENSUS_K else cluster_from_coassociation(coassociation["biology"], k)
        labels_n = consensus["no_biology"] if k == CONSENSUS_K else cluster_from_coassociation(coassociation["no_biology"], k)
        sensitivity_rows.append({
            "k": k,
            "biology_cluster_count": len(np.unique(labels_b)),
            "no_biology_cluster_count": len(np.unique(labels_n)),
            "cross_condition_ari": adjusted_rand_score(labels_b, labels_n),
            "cross_condition_nmi": normalized_mutual_info_score(labels_b, labels_n),
        })
    sensitivity = pd.DataFrame(sensitivity_rows)
    sensitivity.to_csv(OUTPUT_DIR / "consensus_k_sensitivity.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(sensitivity["k"], sensitivity["cross_condition_ari"], marker="o", label="ARI")
    ax.plot(sensitivity["k"], sensitivity["cross_condition_nmi"], marker="o", label="NMI")
    ax.set_xlabel("Fixed consensus K")
    ax.set_ylabel("Between-condition agreement")
    ax.set_title("Sensitivity of consensus comparison to K")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "consensus_k_sensitivity.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "analysis": "Consensus partitions and cell-membership comparison",
        "consensus_method": "Cell co-association fraction across selected partitions; average-linkage agglomerative clustering",
        "primary_consensus_k": CONSENSUS_K,
        "sensitivity_k_range": [K_MIN, K_MAX],
        "expected_runs_per_condition": EXPECTED_RUNS,
        "n_cells": int(len(cell_ids)),
        "runs_per_condition": {condition: len(partitions[condition]) for condition in CONDITIONS},
        "cross_condition_ari": float(comparison.loc[0, "cross_condition_ari"]),
        "cross_condition_nmi": float(comparison.loc[0, "cross_condition_nmi"]),
        "cells_differing_after_optimal_label_alignment": int(len(changed)),
        "fraction_differing_after_optimal_label_alignment": float(len(changed) / len(membership)),
        "python_sklearn_version": sklearn.__version__,
        "interpretation_note": "Consensus agreement does not establish biological validity; numeric cluster IDs are arbitrary.",
    }
    with (OUTPUT_DIR / "consensus_analysis_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nPrimary comparison:")
    print(comparison.to_string(index=False))
    print(f"Cells differing after optimal one-to-one label alignment: {len(changed):,}/{len(membership):,} ({len(changed)/len(membership):.1%})")
    print("\nK sensitivity:")
    print(sensitivity.to_string(index=False))
    print("\nLargest cluster overlaps:")
    print(overlap_long.head(10).to_string(index=False))
    print(f"\nFinished. Outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
