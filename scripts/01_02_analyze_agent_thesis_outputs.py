#!/usr/bin/env python3
"""
Thesis-focused descriptive analysis of a saved multi-run agent experiment.

This script does not rerun the agent, clustering, or LLM. It reads saved
iteration logs and labels, then produces:
  - an iteration-level parameter/metric table;
  - a selected-best-partition table including cluster sizes;
  - a compact cluster-size-vector table;
  - parameter-trajectory and clustering-metric-trajectory figures.

Consensus clustering and consensus-based ARI/NMI analyses are intentionally
excluded. Use the dedicated repeatability/comparison script for partition
agreement and stability analyses.

Run from the project root:
    python 01_02_analyze_agent_thesis_outputs.py experiments/<experiment-folder> --condition biology-informed
    python 01_02_analyze_agent_thesis_outputs.py experiments/<experiment-folder> --condition no-biology
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PARAMETERS = ["n_neighbors", "n_pcs", "resolution"]
METRIC_ALIASES = {
    "silhouette": ["silhouette_score", "silhouette"],
    "davies_bouldin": ["davies_bouldin_score", "davies_bouldin", "dbi"],
    "wc_dispersion": ["wc_dispersion_score", "wc_dispersion"],
}


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def metric_value(metrics: dict, alias: str) -> float:
    """Read a metric using supported historical key names."""
    for key in METRIC_ALIASES[alias]:
        if metrics.get(key) is not None:
            try:
                return float(metrics[key])
            except (TypeError, ValueError):
                continue
    return float("nan")


def load_labels(path: Path, expected_n: int) -> np.ndarray:
    labels = np.asarray(np.load(path, allow_pickle=False)).astype(str).reshape(-1)
    if len(labels) != expected_n:
        raise ValueError(f"{path.name}: {len(labels)} labels; expected {expected_n}")
    if len(np.unique(labels)) < 2:
        raise ValueError(f"{path.name}: fewer than two clusters")
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_dir", type=Path, help="Folder containing run_summary.json")
    parser.add_argument(
        "--condition",
        required=True,
        choices=["biology-informed", "no-biology"],
        help="Condition label used in figure titles and metadata.",
    )
    args = parser.parse_args()

    condition_title = (
        "Biology-informed" if args.condition == "biology-informed" else "No-biology"
    )
    exp_dir = args.experiment_dir.expanduser().resolve()
    summary_path = exp_dir / "run_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Cannot find {summary_path}")

    summary = read_json(summary_path)
    successful = [
        run for run in summary.get("successful_runs", [])
        if run.get("status") == "success"
    ]
    if not successful:
        raise ValueError("run_summary.json contains no successful runs.")

    out_dir = exp_dir / "thesis_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    n_cells = int(successful[0]["n_cells"])
    first_eid = successful[0]["experiment_id"]
    ref_cell_ids_path = exp_dir / f"{first_eid}_cell_ids.npy"
    if not ref_cell_ids_path.is_file():
        raise FileNotFoundError(f"Cannot find cell ID file: {ref_cell_ids_path}")
    ref_cell_ids = np.load(ref_cell_ids_path, allow_pickle=False).astype(str).reshape(-1)
    if len(ref_cell_ids) != n_cells or len(set(ref_cell_ids)) != n_cells:
        raise ValueError("Reference cell IDs have an invalid length or duplicates.")

    trajectory_rows = []
    final_rows = []

    for run in successful:
        eid = run["experiment_id"]
        if int(run["n_cells"]) != n_cells:
            raise ValueError(f"{eid}: cell count differs from the first successful run.")

        cell_path = exp_dir / f"{eid}_cell_ids.npy"
        if not cell_path.is_file():
            raise FileNotFoundError(f"Cannot find cell ID file: {cell_path}")
        cell_ids = np.load(cell_path, allow_pickle=False).astype(str).reshape(-1)
        if not np.array_equal(cell_ids, ref_cell_ids):
            raise ValueError(f"{eid}: cell IDs/order differ from the first run.")

        log_path = exp_dir / f"{eid}.json"
        log = read_json(log_path) if log_path.exists() else {}
        log_iterations = {
            int(item.get("iteration", idx)): item
            for idx, item in enumerate(log.get("iterations", []))
        }

        saved_iterations = sorted(
            run.get("saved_iterations", []), key=lambda item: int(item["iteration"])
        )
        labels_by_iter = {}

        for item in saved_iterations:
            iteration = int(item["iteration"])
            labels_path = exp_dir / item["labels_file"]
            labels = load_labels(labels_path, n_cells)
            actual_k = len(np.unique(labels))
            if actual_k != int(item["n_clusters"]):
                raise ValueError(
                    f"{labels_path.name}: cluster count does not match run_summary.json."
                )
            labels_by_iter[iteration] = labels

            log_item = log_iterations.get(iteration, {})
            params = log_item.get("parameters") or {}
            metrics = log_item.get("metrics") or {}
            row = {
                "experiment_id": eid,
                "run_index": run.get("run_index"),
                "leiden_seed": run.get("leiden_seed"),
                "llm_seed": run.get("llm_seed", summary.get("llm_seed")),
                "iteration": iteration,
                "n_cells": n_cells,
                "n_clusters": actual_k,
                "is_selected_best": iteration == int(run["selected_iteration"]),
                "n_neighbors": params.get("n_neighbors"),
                "n_pcs": params.get("n_pcs"),
                "resolution": params.get("resolution"),
                "silhouette": metric_value(metrics, "silhouette"),
                "davies_bouldin": metric_value(metrics, "davies_bouldin"),
                "wc_dispersion": metric_value(metrics, "wc_dispersion"),
            }

            # For the selected iteration, use saved summary values if logs omit them.
            if row["is_selected_best"]:
                selected_params = run.get("selected_parameters") or {}
                for parameter in PARAMETERS:
                    if row[parameter] is None:
                        row[parameter] = selected_params.get(parameter)
                selected_metrics = run.get("selected_metrics") or {}
                for metric in METRIC_ALIASES:
                    if pd.isna(row[metric]):
                        row[metric] = metric_value(selected_metrics, metric)

            trajectory_rows.append(row)

        selected_iteration = int(run["selected_iteration"])
        if selected_iteration not in labels_by_iter:
            raise ValueError(
                f"{eid}: selected iteration {selected_iteration} has no saved labels."
            )
        selected_labels = labels_by_iter[selected_iteration]

        # Cluster sizes are reported as counts. Cluster labels are arbitrary identifiers,
        # so also save a descending size vector that does not imply matching identities.
        observed_sizes = pd.Series(selected_labels).value_counts()
        selected_cluster_sizes = {
            str(label): int(count)
            for label, count in observed_sizes.sort_index().items()
        }
        selected_cluster_size_vector = sorted(
            [int(count) for count in observed_sizes.tolist()], reverse=True
        )

        final_row = {
            "experiment_id": eid,
            "run_index": run.get("run_index"),
            "leiden_seed": run.get("leiden_seed"),
            "llm_seed": run.get("llm_seed", summary.get("llm_seed")),
            "selected_iteration": selected_iteration,
            "n_cells": n_cells,
            "n_clusters": int(len(np.unique(selected_labels))),
            "selected_parameters": json.dumps(
                run.get("selected_parameters", {}), sort_keys=True
            ),
            "selected_cluster_sizes": json.dumps(selected_cluster_sizes, sort_keys=True),
            "selected_cluster_size_vector": json.dumps(selected_cluster_size_vector),
        }
        selected_metrics = run.get("selected_metrics") or {}
        for metric in METRIC_ALIASES:
            value = metric_value(selected_metrics, metric)
            final_row[f"selected_{metric}"] = None if np.isnan(value) else value
        final_rows.append(final_row)

    trajectory_df = pd.DataFrame(trajectory_rows).sort_values(
        ["run_index", "iteration"]
    )
    final_df = pd.DataFrame(final_rows).sort_values("run_index")

    trajectory_path = out_dir / "iteration_trajectory_table.csv"
    final_path = out_dir / "selected_best_partition_table.csv"
    size_vector_path = out_dir / "selected_cluster_size_vectors.csv"
    trajectory_df.to_csv(trajectory_path, index=False)
    final_df.to_csv(final_path, index=False)
    final_df[
        [
            "experiment_id", "run_index", "leiden_seed", "llm_seed",
            "selected_iteration", "n_clusters", "selected_cluster_size_vector",
        ]
    ].to_csv(size_vector_path, index=False)

    run_labels = {
        run["experiment_id"]: f"Run {run.get('run_index')}"
        for run in successful
    }

    # Parameter trajectories, with a star marking the selected iteration.
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, parameter in zip(axes, PARAMETERS):
        for eid, group in trajectory_df.groupby("experiment_id", sort=False):
            group = group.sort_values("iteration")
            ax.plot(
                group["iteration"], group[parameter], marker="o",
                linewidth=1.2, label=run_labels.get(eid, eid),
            )
            selected = group[group["is_selected_best"]]
            if not selected.empty and selected[parameter].notna().any():
                ax.scatter(
                    selected["iteration"], selected[parameter], marker="*",
                    s=110, edgecolors="black", linewidths=0.5, zorder=5,
                )
        ax.set_title(parameter.replace("_", " ").title())
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Parameter value")
        ax.grid(alpha=0.25)
    axes[-1].legend(
        fontsize=6, frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left"
    )
    fig.suptitle(f"{condition_title}: parameter trajectories (star = selected iteration)")
    fig.tight_layout()
    parameter_png = out_dir / f"fig_parameter_trajectories_{args.condition}.png"
    parameter_pdf = out_dir / f"fig_parameter_trajectories_{args.condition}.pdf"
    fig.savefig(parameter_png, dpi=250, bbox_inches="tight")
    fig.savefig(parameter_pdf, bbox_inches="tight")
    plt.close(fig)

    # Clustering metric trajectories.
    metric_specs = [
        ("silhouette", "Silhouette score"),
        ("davies_bouldin", "Davies–Bouldin index"),
        ("wc_dispersion", "WC-dispersion"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, (metric, title) in zip(axes, metric_specs):
        for eid, group in trajectory_df.groupby("experiment_id", sort=False):
            group = group.sort_values("iteration").dropna(subset=[metric])
            if group.empty:
                continue
            ax.plot(
                group["iteration"], group[metric], marker="o",
                linewidth=1.1, markersize=4, label=run_labels.get(eid, eid),
            )
            selected = group[group["is_selected_best"]]
            if not selected.empty:
                ax.scatter(
                    selected["iteration"], selected[metric], marker="*",
                    s=110, edgecolors="black", linewidths=0.5, zorder=5,
                )
        ax.set_title(title)
        ax.set_xlabel("Iteration")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Metric value")
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"{condition_title}: clustering metric trajectories (star = selected iteration)")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    metrics_png = out_dir / f"fig_metric_trajectories_{args.condition}.png"
    metrics_pdf = out_dir / f"fig_metric_trajectories_{args.condition}.pdf"
    fig.savefig(metrics_png, dpi=250, bbox_inches="tight")
    fig.savefig(metrics_pdf, bbox_inches="tight")
    plt.close(fig)

    readme = {
        "condition": args.condition,
        "experiment_directory": str(exp_dir),
        "analysis_output_directory": str(out_dir),
        "n_successful_runs": len(successful),
        "n_failed_runs": int(summary.get("n_failed", len(summary.get("failed_runs", [])))),
        "n_cells": n_cells,
        "outputs": [
            trajectory_path.name,
            final_path.name,
            size_vector_path.name,
            parameter_png.name,
            parameter_pdf.name,
            metrics_png.name,
            metrics_pdf.name,
        ],
        "scope": [
            "Descriptive analysis of saved iterations and selected partitions.",
            "No agent, LLM, or clustering rerun is performed.",
            "Cluster-size vectors compare sizes only and do not align cluster identities.",
            "Consensus clustering and consensus-based ARI/NMI are excluded.",
            "Use the dedicated repeatability/comparison analysis for partition agreement and stability.",
        ],
    }
    readme_path = out_dir / "analysis_readme.json"
    readme_path.write_text(json.dumps(readme, indent=2), encoding="utf-8")

    print(f"Analysis complete: {out_dir}")
    print(f"Condition: {condition_title}")
    print(f"Successful runs: {len(successful)}; cells per run: {n_cells}")
    print("Key outputs:")
    for path in [
        trajectory_path, final_path, size_vector_path,
        parameter_png, parameter_pdf, metrics_png, metrics_pdf, readme_path,
    ]:
        print(f" - {path}")


if __name__ == "__main__":
    main()
