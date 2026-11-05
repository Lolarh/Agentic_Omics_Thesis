#!/usr/bin/env python3
"""Build repeatability tables and figures from saved PBMC3k agent-run outputs.

This script does NOT rerun Scanpy clustering, the optimization agent, or LLM calls.
It loads saved selected partitions for the existing repeatability summaries, and
loads every saved iteration partition for the cross-condition matched-parameter
comparison. It validates cell IDs and exports summaries, tables, and figures.

saves the following:
biology_repeatability_analysis/
Biology-informed runs: pairwise ARI/NMI, heatmaps, run inventories, and stability summaries.

no_biology_repeatability_analysis/
Equivalent repeatability results for the no-biology condition.

final_selected_partition_inventory/
Selected partition inventory, cluster-size summary, and pairwise comparisons. Script 03 reads the inventory CSV from here.

repeatability_condition_comparison/
Cross-condition comparison tables, matched-parameter iteration comparisons, and combined figures.

Run script:
    python scripts/02_run_repeatability_analysis_all_iterations.py
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

# Project paths are defined here so you do not need to pass command-line options.
PROJECT_DIR = Path("/Users/lola/Desktop/Agentic_Thesis_copy")
EXPERIMENTS_DIR = PROJECT_DIR / "experiments"
OUTPUT_ROOT = PROJECT_DIR / "thesis_notebooks_20261029"
SMALL_CLUSTER_THRESHOLD = 30

BIO_DIR = EXPERIMENTS_DIR / "llm_seed42_agent_repeatability_20261023_091907_614382"
NO_BIO_DIR = EXPERIMENTS_DIR / "llm_seed42_agent_repeatability_20261022_165932_939106"


def find_summary(experiment_dir: Path) -> Path:
    direct = experiment_dir / "run_summary.json"
    if direct.is_file():
        return direct
    matches = list(experiment_dir.glob("**/run_summary.json")) if experiment_dir.exists() else []
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one run_summary.json in {experiment_dir}; found {len(matches)}. "
            "Check that the experiment folder contains its run_summary.json file."
        )
    return matches[0]


def locate_saved_file(root: Path, reference: str) -> Path:
    """Resolve a file reference in the experiment folder, allowing unique basename lookup."""
    if not reference:
        raise ValueError("Empty labels/cell-ID file reference in run summary.")
    raw = Path(str(reference).replace("\\", "/"))
    candidates = [raw] if raw.is_absolute() else [root / raw, root / raw.name]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    matches = list(root.glob(f"**/{raw.name}"))
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(
        f"Could not uniquely locate {reference!r} under {root}; found {len(matches)} basename matches."
    )


def load_array(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.load(path, allow_pickle=True).reshape(-1)
    if suffix == ".npz":
        with np.load(path, allow_pickle=True) as archive:
            if len(archive.files) != 1:
                raise ValueError(f"Expected one array in {path}; found {archive.files}.")
            return archive[archive.files[0]].reshape(-1)
    if suffix == ".csv":
        return pd.read_csv(path, header=None).iloc[:, -1].to_numpy().reshape(-1)
    raise ValueError(f"Unsupported saved array format: {path}")


def find_value_recursive(obj: Any, keys: list[str]) -> Any:
    if isinstance(obj, dict):
        for key in keys:
            if key in obj and obj[key] is not None:
                return obj[key]
        for value in obj.values():
            found = find_value_recursive(value, keys)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for value in obj:
            found = find_value_recursive(value, keys)
            if found is not None:
                return found
    return None


def selected_iteration_record(run: dict[str, Any]) -> dict[str, Any]:
    selected = run.get("selected_iteration")
    records = run.get("saved_iterations", [])
    selected_records = [r for r in records if str(r.get("iteration")) == str(selected)]
    if not selected_records:
        raise KeyError(f"No saved iteration matches selected_iteration={selected!r} in run {run.get('run_index')}.")
    if len(selected_records) > 1:
        flagged = [r for r in selected_records if r.get("is_selected", False)]
        if len(flagged) == 1:
            return flagged[0]
        raise ValueError(f"Ambiguous saved iteration records in run {run.get('run_index')}.")
    return selected_records[0]


def load_condition(experiment_dir: Path, condition: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    summary_path = find_summary(experiment_dir)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    actual = str(summary.get("condition", "")).lower().replace("-", "_")
    expected = condition.lower().replace("-", "_")
    if actual != expected:
        raise ValueError(f"Condition mismatch in {summary_path}: expected {expected!r}, found {actual!r}.")

    root = summary_path.parent
    successful = summary.get("successful_runs", [])
    if not successful:
        raise ValueError(f"No successful runs recorded in {summary_path}.")

    loaded: list[dict[str, Any]] = []
    for fallback_index, run in enumerate(successful, start=1):
        record = selected_iteration_record(run)
        labels_path = locate_saved_file(root, record.get("labels_file", ""))
        ids_path = locate_saved_file(root, record.get("cell_ids_file", ""))
        labels = load_array(labels_path).astype(str)
        cell_ids = load_array(ids_path).astype(str)
        if len(labels) != len(cell_ids):
            raise ValueError(f"{condition} run {run.get('run_index', fallback_index)}: labels and cell IDs differ in length.")
        if len(set(cell_ids.tolist())) != len(cell_ids):
            raise ValueError(f"{condition} run {run.get('run_index', fallback_index)} has duplicate cell IDs.")
        expected_n = run.get("n_cells")
        if expected_n is not None and int(expected_n) != len(labels):
            raise ValueError(f"Cell count mismatch for {condition} run {run.get('run_index', fallback_index)}.")
        # Sort by cell ID so comparisons are aligned by identity, not assumed array order.
        order = np.argsort(cell_ids)
        labels, cell_ids = labels[order], cell_ids[order]
        n_clusters = len(np.unique(labels))
        summary_clusters = run.get("n_clusters")
        if summary_clusters is not None and int(summary_clusters) != n_clusters:
            raise ValueError(
                f"Cluster-count mismatch for {condition} run {run.get('run_index', fallback_index)}: "
                f"labels={n_clusters}, summary={summary_clusters}."
            )
        params = run.get("selected_parameters") or {}
        metrics = run.get("selected_metrics") or {}
        loaded.append({
            "condition": condition,
            "run_index": int(run.get("run_index", fallback_index)),
            "selected_iteration": run.get("selected_iteration"),
            "experiment_id": run.get("experiment_id", ""),
            "labels": labels,
            "cell_ids": cell_ids,
            "n_cells": len(labels),
            "n_clusters": n_clusters,
            "labels_path": str(labels_path),
            "cell_ids_path": str(ids_path),
            "run_record": run,
            "iteration_record": record,
            "n_neighbors": find_value_recursive({"params": params, "record": record}, ["n_neighbors"]),
            "resolution": find_value_recursive({"params": params, "record": record}, ["resolution"]),
            "n_pcs": find_value_recursive({"params": params, "record": record}, ["n_pcs"]),
            "silhouette": find_value_recursive({"metrics": metrics, "record": record}, ["silhouette", "silhouette_score", "silhouette_avg"]),
            "davies_bouldin": find_value_recursive({"metrics": metrics, "record": record}, ["davies_bouldin", "davies_bouldin_score", "davies_bouldin_index", "dbi"]),
        })

    expected_success = summary.get("n_successful")
    if expected_success is not None and int(expected_success) != len(loaded):
        raise ValueError(f"Summary says {expected_success} successful runs but {len(loaded)} were loaded for {condition}.")
    reference_ids = loaded[0]["cell_ids"]
    for item in loaded:
        if not np.array_equal(item["cell_ids"], reference_ids):
            raise ValueError(f"Cell IDs differ in {condition} run {item['run_index']} after alignment.")
    return summary, sorted(loaded, key=lambda x: x["run_index"])


def pairwise_condition(runs: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    n = len(runs)
    ari_matrix, nmi_matrix = np.eye(n), np.eye(n)
    rows = []
    for i, j in combinations(range(n), 2):
        ari = adjusted_rand_score(runs[i]["labels"], runs[j]["labels"])
        nmi = normalized_mutual_info_score(runs[i]["labels"], runs[j]["labels"])
        ari_matrix[i, j] = ari_matrix[j, i] = ari
        nmi_matrix[i, j] = nmi_matrix[j, i] = nmi
        rows.append({"run_i": runs[i]["run_index"], "run_j": runs[j]["run_index"], "ari": ari, "nmi": nmi})
    pairwise = pd.DataFrame(rows, columns=["run_i", "run_j", "ari", "nmi"])
    stats = pd.DataFrame([
        {"metric": metric, "n_pairs": len(pairwise), "mean": pairwise[metric].mean(),
         "median": pairwise[metric].median(), "std": pairwise[metric].std(ddof=1),
         "min": pairwise[metric].min(), "max": pairwise[metric].max()}
        for metric in ["ari", "nmi"]
    ])
    return pairwise, stats, ari_matrix, nmi_matrix


def save_heatmap(matrix: np.ndarray, labels: list[str], title: str, path: Path, show: bool) -> None:
    """Save a consistently scaled, annotated pairwise similarity heatmap."""
    n = len(labels)
    fig, ax = plt.subplots(figsize=(max(8, 1.15 * n), max(6, 0.95 * n)))
    image = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_title(title, pad=12)
    ax.set_xlabel("Run")
    ax.set_ylabel("Run")
    ax.set_xticks(range(n), labels, rotation=30, ha="right")
    ax.set_yticks(range(n), labels)

    # Annotate each cell to make individual run-pair comparisons easy to explain.
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            if np.isfinite(value):
                ax.text(
                    j, i, f"{value:.2f}",
                    ha="center", va="center", fontsize=8, color="black"
                )

    fig.colorbar(image, ax=ax, label="Similarity", fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)



def load_all_iteration_records(experiment_dir: Path, condition: str) -> list[dict[str, Any]]:
    """Load every saved iteration partition and its parameters from an experiment."""
    summary_path = find_summary(experiment_dir)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    root = summary_path.parent
    records: list[dict[str, Any]] = []

    for run_summary in summary.get("successful_runs", []):
        experiment_id = run_summary.get("experiment_id", "")
        run_path = root / f"{experiment_id}.json"
        if not run_path.is_file():
            matches = list(root.glob(f"**/{experiment_id}.json"))
            if len(matches) != 1:
                raise FileNotFoundError(
                    f"Could not uniquely locate run JSON for {experiment_id!r}; "
                    f"found {len(matches)} matches."
                )
            run_path = matches[0]

        run_data = json.loads(run_path.read_text(encoding="utf-8"))
        iteration_by_index = {
            int(item["iteration"]): item
            for item in run_data.get("iterations", [])
            if "iteration" in item
        }
        saved_iterations = run_summary.get("saved_iterations", [])
        if not saved_iterations:
            raise ValueError(
                f"No saved_iterations listed for {condition} run "
                f"{run_summary.get('run_index')} in {summary_path}."
            )

        for saved in saved_iterations:
            iteration_index = int(saved["iteration"])
            iteration_data = iteration_by_index.get(iteration_index)
            if iteration_data is None:
                raise KeyError(
                    f"Iteration {iteration_index} listed in summary but absent "
                    f"from {run_path.name}."
                )

            labels_path = locate_saved_file(root, saved.get("labels_file", ""))
            ids_path = locate_saved_file(root, saved.get("cell_ids_file", ""))
            labels = load_array(labels_path).astype(str)
            cell_ids = load_array(ids_path).astype(str)

            if len(labels) != len(cell_ids):
                raise ValueError(
                    f"{condition} run {run_summary.get('run_index')} iteration "
                    f"{iteration_index}: labels and cell IDs differ in length."
                )
            if len(set(cell_ids.tolist())) != len(cell_ids):
                raise ValueError(
                    f"Duplicate cell IDs in {condition} run "
                    f"{run_summary.get('run_index')} iteration {iteration_index}."
                )

            order = np.argsort(cell_ids)
            labels, cell_ids = labels[order], cell_ids[order]
            params = iteration_data.get("parameters") or {}
            metrics = iteration_data.get("metrics") or {}
            actual_clusters = len(np.unique(labels))
            reported_clusters = metrics.get("n_clusters", saved.get("n_clusters"))
            if reported_clusters is not None and int(reported_clusters) != actual_clusters:
                raise ValueError(
                    f"Cluster count mismatch in {condition} run "
                    f"{run_summary.get('run_index')} iteration {iteration_index}: "
                    f"labels={actual_clusters}, metadata={reported_clusters}."
                )

            records.append({
                "condition": condition,
                "run_index": int(run_summary.get("run_index", run_data.get("run_index", 0))),
                "iteration": iteration_index,
                "n_neighbors": params.get("n_neighbors"),
                "n_pcs": params.get("n_pcs"),
                "resolution": params.get("resolution"),
                "n_clusters": actual_clusters,
                "n_cells": len(labels),
                "labels": labels,
                "cell_ids": cell_ids,
                "labels_path": str(labels_path),
                "cell_ids_path": str(ids_path),
                "experiment_id": experiment_id,
            })
    return records


def main() -> None:
    project_dir = PROJECT_DIR
    bio_dir = BIO_DIR
    no_bio_dir = NO_BIO_DIR

    output_bio = OUTPUT_ROOT / "biology_repeatability_analysis"
    output_no_bio = OUTPUT_ROOT / "no_biology_repeatability_analysis"
    output_phase2 = OUTPUT_ROOT / "final_selected_partition_inventory"
    output_comparison = OUTPUT_ROOT / "repeatability_condition_comparison"
    for folder in [output_bio, output_no_bio, output_phase2, output_comparison]:
        folder.mkdir(parents=True, exist_ok=True)

    print("Loading saved results only; clustering and LLM optimization will NOT be rerun.")
    print(f"Project: {project_dir}")
    print(f"Biology source: {bio_dir}")
    print(f"No-biology source: {no_bio_dir}")
    bio_summary, bio_runs = load_condition(bio_dir, "biology")
    no_bio_summary, no_bio_runs = load_condition(no_bio_dir, "no_biology")
    all_runs = bio_runs + no_bio_runs

    reference_ids = all_runs[0]["cell_ids"]
    for item in all_runs:
        if not np.array_equal(item["cell_ids"], reference_ids):
            raise ValueError(f"Cell IDs differ across conditions for {item['condition']} run {item['run_index']}.")
    print(f"Validation passed: {len(bio_runs)} biology-informed and {len(no_bio_runs)} no-biology runs; {len(reference_ids)} aligned cells each.")

    # Selected partition inventory and cluster-size summary.
    inventory_rows, size_rows = [], []
    for item in all_runs:
        inventory_rows.append({
            "condition": item["condition"], "run_index": item["run_index"],
            "selected_iteration": item["selected_iteration"], "n_cells": item["n_cells"],
            "n_clusters": item["n_clusters"], "labels_file": Path(item["labels_path"]).name,
            "cell_ids_file": Path(item["cell_ids_path"]).name,
        })
        sizes = pd.Series(item["labels"]).value_counts().sort_values(ascending=False)
        size_rows.append({
            "condition": item["condition"], "run_index": item["run_index"],
            "selected_iteration": item["selected_iteration"], "n_cells": item["n_cells"],
            "n_clusters": int(sizes.size), "smallest_cluster_size": int(sizes.min()),
            "median_cluster_size": float(sizes.median()), "largest_cluster_size": int(sizes.max()),
            "largest_cluster_fraction": float(sizes.max() / item["n_cells"]),
            "small_clusters_below_threshold": int((sizes < SMALL_CLUSTER_THRESHOLD).sum()),
            "cluster_sizes_descending": ";".join(map(str, sizes.astype(int).tolist())),
        })
    partition_inventory = pd.DataFrame(inventory_rows).sort_values(["condition", "run_index"])
    cluster_sizes = pd.DataFrame(size_rows).sort_values(["condition", "run_index"])
    partition_inventory.to_csv(output_phase2 / "selected_partition_file_inventory.csv", index=False)
    cluster_sizes.to_csv(output_phase2 / "selected_partition_cluster_size_summary.csv", index=False)

    # Per-condition validation, inventories, pairwise agreement, heatmaps and distributions.
    condition_data = []
    for condition, runs, outdir, prefix in [
        ("Biology-informed", bio_runs, output_bio, "biology"),
        ("No-biology", no_bio_runs, output_no_bio, "no_biology"),
    ]:
        pairwise, stats, ari_matrix, nmi_matrix = pairwise_condition(runs)
        run_inventory = pd.DataFrame([{k: item[k] for k in [
            "run_index", "selected_iteration", "n_neighbors", "resolution", "n_pcs", "n_clusters", "silhouette", "davies_bouldin"
        ]} for item in runs])
        validation = pd.DataFrame([{
            "run_index": item["run_index"], "selected_iteration": item["selected_iteration"],
            "n_cells": item["n_cells"], "n_unique_cell_ids": len(set(item["cell_ids"].tolist())),
            "n_clusters": item["n_clusters"], "labels_file": Path(item["labels_path"]).name,
            "cell_ids_file": Path(item["cell_ids_path"]).name,
        } for item in runs])
        run_inventory.to_csv(outdir / f"{prefix}_selected_run_inventory.csv", index=False)
        validation.to_csv(outdir / f"{prefix}_run_validation.csv", index=False)
        pairwise.to_csv(outdir / f"{prefix}_pairwise_ari_nmi.csv", index=False)
        stats.to_csv(outdir / f"{prefix}_pairwise_summary.csv", index=False)

        run_lookup = run_inventory.set_index("run_index")
        lowest = pairwise.sort_values("ari").head(10).copy()
        for suffix, run_col in [("i", "run_i"), ("j", "run_j")]:
            for col in ["n_clusters", "n_neighbors", "resolution", "n_pcs"]:
                if col in run_lookup:
                    lowest[f"{col}_{suffix}"] = lowest[run_col].map(run_lookup[col])
        lowest.to_csv(outdir / f"{prefix}_lowest_ari_pairs.csv", index=False)
        run_labels = [str(item["run_index"]) for item in runs]
        save_heatmap(ari_matrix, run_labels, f"{condition}: pairwise ARI", outdir / f"{prefix}_pairwise_ari_heatmap.png", False)
        save_heatmap(nmi_matrix, run_labels, f"{condition}: pairwise NMI", outdir / f"{prefix}_pairwise_nmi_heatmap.png", False)

        # Also save the four thesis-facing heatmaps together in the comparison folder.
        # These are the same matrices used for the per-condition figures above.
        comparison_prefix = "biology_informed" if prefix == "biology" else "no_biology"
        save_heatmap(
            ari_matrix, run_labels,
            f"Pairwise ARI: selected best partitions ({condition})",
            output_comparison / f"pairwise_ari_{comparison_prefix}.png",
            False,
        )
        save_heatmap(
            nmi_matrix, run_labels,
            f"Pairwise NMI: selected best partitions ({condition})",
            output_comparison / f"pairwise_nmi_{comparison_prefix}.png",
            False,
        )

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        shared_bins = np.linspace(0, 1, 11)
        for ax, metric, label in [(axes[0], "ari", "Adjusted Rand Index (ARI)"), (axes[1], "nmi", "Normalized Mutual Information (NMI)")]:
            ax.hist(pairwise[metric].dropna(), bins=shared_bins, edgecolor="black")
            ax.set_title(label)
            ax.set_xlabel(label)
            ax.set_ylabel("Number of run pairs")
            ax.set_xlim(0, 1)
        fig.suptitle(f"{condition}: pairwise agreement")
        fig.tight_layout()
        fig.savefig(outdir / f"{prefix}_pairwise_metric_distributions.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        condition_data.append((condition, runs, pairwise, stats, run_inventory))

    # Pairwise comparisons across all selected partitions.
    cross_rows = []
    for condition, runs in [("biology", bio_runs), ("no_biology", no_bio_runs)]:
        for a, b in combinations(runs, 2):
            cross_rows.append({"comparison_type": "within_condition", "condition_a": condition,
                               "run_a": a["run_index"], "condition_b": condition, "run_b": b["run_index"],
                               "ari": adjusted_rand_score(a["labels"], b["labels"]),
                               "nmi": normalized_mutual_info_score(a["labels"], b["labels"])})
    for a in bio_runs:
        for b in no_bio_runs:
            cross_rows.append({"comparison_type": "between_conditions", "condition_a": "biology",
                               "run_a": a["run_index"], "condition_b": "no_biology", "run_b": b["run_index"],
                               "ari": adjusted_rand_score(a["labels"], b["labels"]),
                               "nmi": normalized_mutual_info_score(a["labels"], b["labels"])})
    selected_pairwise = pd.DataFrame(cross_rows)
    selected_pairwise.to_csv(output_phase2 / "selected_partition_pairwise_ari_nmi.csv", index=False)

    # Compare ALL saved iterations across conditions, not only selected/best iterations.
    bio_iterations = load_all_iteration_records(bio_dir, "biology")
    no_bio_iterations = load_all_iteration_records(no_bio_dir, "no_biology")
    iteration_reference_ids = bio_iterations[0]["cell_ids"]
    for item in bio_iterations + no_bio_iterations:
        if not np.array_equal(item["cell_ids"], iteration_reference_ids):
            raise ValueError(
                "Cell IDs differ across saved iterations after alignment: "
                f"{item['condition']} run {item['run_index']} iteration {item['iteration']}."
            )

    matched_parameter_rows = []
    parameter_names = ["n_neighbors", "n_pcs", "resolution"]
    for a in bio_iterations:
        for b in no_bio_iterations:
            params_a = tuple(float(a[p]) if a[p] is not None else np.nan for p in parameter_names)
            params_b = tuple(float(b[p]) if b[p] is not None else np.nan for p in parameter_names)
            if any(np.isnan(x) for x in params_a + params_b):
                continue
            if not np.allclose(params_a, params_b, rtol=0.0, atol=1e-12):
                continue

            ari = float(adjusted_rand_score(a["labels"], b["labels"]))
            nmi = float(normalized_mutual_info_score(a["labels"], b["labels"]))
            matched_parameter_rows.append({
                "n_neighbors": a["n_neighbors"],
                "n_pcs": a["n_pcs"],
                "resolution": a["resolution"],
                "biology_run": a["run_index"],
                "biology_iteration": a["iteration"],
                "biology_n_clusters": a["n_clusters"],
                "no_biology_run": b["run_index"],
                "no_biology_iteration": b["iteration"],
                "no_biology_n_clusters": b["n_clusters"],
                "same_cluster_count": a["n_clusters"] == b["n_clusters"],
                "biology_labels_file": Path(a["labels_path"]).name,
                "no_biology_labels_file": Path(b["labels_path"]).name,
                "n_cells": a["n_cells"],
                "ari": ari,
                "nmi": nmi,
                "identical_partition": bool(
                    np.isclose(ari, 1.0, atol=1e-12)
                    and np.isclose(nmi, 1.0, atol=1e-12)
                ),
            })

    matched_columns = [
        "n_neighbors", "n_pcs", "resolution",
        "biology_run", "biology_iteration", "biology_n_clusters",
        "no_biology_run", "no_biology_iteration", "no_biology_n_clusters",
        "same_cluster_count", "biology_labels_file", "no_biology_labels_file",
        "n_cells", "ari", "nmi", "identical_partition",
    ]
    matched_parameters = pd.DataFrame(matched_parameter_rows, columns=matched_columns)
    if not matched_parameters.empty:
        matched_parameters = matched_parameters.sort_values(
            ["n_neighbors", "n_pcs", "resolution", "biology_run",
             "biology_iteration", "no_biology_run", "no_biology_iteration"]
        )

    # Canonical full-trajectory comparison output.
    iteration_comparison_dir = output_comparison
    iteration_comparison_dir.mkdir(parents=True, exist_ok=True)
    comparison_csv = iteration_comparison_dir / "same_parameter_cross_condition_partition_comparison.csv"
    matched_parameters.to_csv(comparison_csv, index=False)

    if not matched_parameters.empty:
        unique_configs = matched_parameters[parameter_names].drop_duplicates()
        summary_rows = [{
            "matched_iteration_pairs": len(matched_parameters),
            "unique_shared_parameter_combinations": len(unique_configs),
            "identical_partition_pairs": int(matched_parameters["identical_partition"].sum()),
            "fraction_identical": float(matched_parameters["identical_partition"].mean()),
            "mean_ari": float(matched_parameters["ari"].mean()),
            "min_ari": float(matched_parameters["ari"].min()),
            "max_ari": float(matched_parameters["ari"].max()),
            "mean_nmi": float(matched_parameters["nmi"].mean()),
            "min_nmi": float(matched_parameters["nmi"].min()),
            "max_nmi": float(matched_parameters["nmi"].max()),
            "biology_iteration_partitions_loaded": len(bio_iterations),
            "no_biology_iteration_partitions_loaded": len(no_bio_iterations),
        }]
        pd.DataFrame(summary_rows).to_csv(
            iteration_comparison_dir / "same_parameter_cross_condition_partition_summary.csv",
            index=False,
        )

    # Condition-level comparison tables and figures.
    combined_runs = pd.concat([
        pd.DataFrame([{**{k: item[k] for k in ["run_index", "selected_iteration", "n_neighbors", "resolution", "n_pcs", "n_clusters", "silhouette", "davies_bouldin"]}, "condition": "Biology-informed"} for item in bio_runs]),
        pd.DataFrame([{**{k: item[k] for k in ["run_index", "selected_iteration", "n_neighbors", "resolution", "n_pcs", "n_clusters", "silhouette", "davies_bouldin"]}, "condition": "No-biology"} for item in no_bio_runs]),
    ], ignore_index=True)
    combined_runs.to_csv(output_comparison / "selected_run_comparison.csv", index=False)
    numeric = [c for c in ["n_clusters", "silhouette", "davies_bouldin"] if c in combined_runs]
    combined_runs.groupby("condition")[numeric].agg(["mean", "median", "std", "min", "max"]).round(6).to_csv(output_comparison / "condition_metric_summary.csv")

    parameter_rows = []
    for param in ["n_neighbors", "n_pcs", "resolution", "n_clusters"]:
        if param in combined_runs:
            tmp = combined_runs.groupby(["condition", param], dropna=False).size().rename("run_count").reset_index()
            tmp["parameter"] = param
            tmp = tmp.rename(columns={param: "selected_value"})
            parameter_rows.append(tmp[["condition", "parameter", "selected_value", "run_count"]])
    if parameter_rows:
        pd.concat(parameter_rows, ignore_index=True).to_csv(output_comparison / "selected_parameter_frequencies.csv", index=False)

    pair_summaries = []
    for condition, runs, pairwise, stats, _ in condition_data:
        s = stats.copy()
        s.insert(0, "condition", condition)
        pair_summaries.append(s)
        pairwise.assign(condition=condition).to_csv(output_comparison / f"{condition.lower().replace('-', '_')}_pairwise_ari_nmi_detail.csv", index=False)
    pd.concat(pair_summaries, ignore_index=True).to_csv(output_comparison / "pairwise_stability_summary_comparison.csv", index=False)

    bins = np.linspace(0, 1, 11)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    for row, (condition, _, pairwise, _, _) in enumerate(condition_data):
        for col, (metric, title) in enumerate([("ari", "Adjusted Rand Index (ARI)"), ("nmi", "Normalized Mutual Information (NMI)")]):
            ax = axes[row, col]
            ax.hist(pairwise[metric].dropna(), bins=bins, edgecolor="black")
            ax.set_title(f"{condition}: {title}")
            ax.set_xlim(0, 1)
            ax.set_xticks(np.linspace(0, 1, 6))
            ax.set_xlabel(title)
            ax.set_ylabel("Number of run pairs")
    fig.suptitle("Pairwise agreement between selected clustering partitions")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_comparison / "both_pairwise_ari_nmi_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # A compact console summary suitable for a supervisor walkthrough.
    print("\nCondition summary (descriptive; pairwise scores share runs):")
    print(combined_runs.groupby("condition")[numeric].agg(["mean", "median", "std"]).round(4).to_string())
    print("\nWithin-condition pairwise agreement:")
    print(pd.concat(pair_summaries, ignore_index=True).round(4).to_string(index=False))
    print("\nCross-condition comparisons across ALL matched saved iterations:")
    if matched_parameters.empty:
        print("No biology-informed/no-biology iteration pairs shared a complete parameter combination.")
    else:
        n_unique_configs = matched_parameters[["n_neighbors", "n_pcs", "resolution"]].drop_duplicates().shape[0]
        print(
            f"Matched iteration pairs: {len(matched_parameters)}; "
            f"unique shared parameter combinations: {n_unique_configs}; "
            f"identical partitions: {int(matched_parameters['identical_partition'].sum())}."
        )
        print(f"Full-trajectory comparison CSV: {comparison_csv}")
    print("\nOutputs written to:")
    for folder in [output_bio, output_no_bio, output_phase2, output_comparison]:
        print(f" - {folder}")
    print("\nNo clustering, agent optimization, or LLM API calls were made.")


if __name__ == "__main__":
    main()
