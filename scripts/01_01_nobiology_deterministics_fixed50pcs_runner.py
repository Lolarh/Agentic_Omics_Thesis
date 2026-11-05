#!/usr/bin/env python3
"""
Run from the Agentic_Thesis project root:
    python 01_01_agent_repeatability_candidate_pcs_with_cluster_sizes.py

This script creates a new timestamped output folder and
never overwrites existing experiment records.
It makes LLM API calls and may incur API costs.
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

# Load environment variables before importing modules that instantiate ChatOpenAI.
load_dotenv(override=True)

from langchain_openai import ChatOpenAI
from src import data_load as dl
from src import preprocessing_pipeline as prp
from src import agent as agent_module
from src.graph import graph
from src.decision import OptimizationDecision, FinalExperimentSelection
from src.experiment_logger import create_experiment_log, save_experiment_log
from src.wt_biology_prompts import PBMC3K_BIOLOGICAL_CONTEXT


def configure_fixed_50pc_evaluation() -> None:
    '''Patch the metric functions used by loaded src modules to use the first 50 PCs.'''
    import sys
    from sklearn.metrics import silhouette_score, davies_bouldin_score

    def fixed_embedding(adata, embedding="X_pca"):
        if embedding != "X_pca":
            raise ValueError("Fixed-50-PC evaluation requires embedding='X_pca'.")
        if "X_pca" not in adata.obsm:
            raise KeyError("PCA embedding 'X_pca' was not found in adata.obsm.")
        X = adata.obsm["X_pca"]
        if X.ndim != 2 or X.shape[1] < EVALUATION_N_PCS:
            available = X.shape[1] if X.ndim == 2 else "non-2D"
            raise ValueError(
                f"Fixed evaluation requires {EVALUATION_N_PCS} PCs; "
                f"available PCA components: {available}."
            )
        return X[:, :EVALUATION_N_PCS]

    def fixed_silhouette(adata, embedding="X_pca", n_pcs=None):
        return silhouette_score(fixed_embedding(adata, embedding), adata.obs["leiden"])

    def fixed_davies_bouldin(adata, embedding="X_pca", n_pcs=None):
        return davies_bouldin_score(fixed_embedding(adata, embedding), adata.obs["leiden"])

    def fixed_wc_dispersion(adata, embedding="X_pca", n_pcs=None):
        import numpy as np
        X = fixed_embedding(adata, embedding)
        labels = adata.obs["leiden"].to_numpy()
        total_dispersion = 0.0
        for cluster in np.unique(labels):
            cluster_points = X[labels == cluster]
            centroid = cluster_points.mean(axis=0)
            total_dispersion += np.sum((cluster_points - centroid) ** 2)
        return float(total_dispersion)

    replacements = {
        "calculate_silhouette_score": fixed_silhouette,
        "calculate_davies_bouldin_score": fixed_davies_bouldin,
        "calculate_wc_dispersion_score": fixed_wc_dispersion,
    }
    patched = []
    for module_name, module in list(sys.modules.items()):
        if not module_name.startswith("src.") or module is None:
            continue
        changed = False
        for name, function in replacements.items():
            if hasattr(module, name):
                setattr(module, name, function)
                changed = True
        if changed:
            patched.append(module_name)

    for module_name, module in list(sys.modules.items()):
        if not module_name.startswith("src.") or module is None:
            continue
        original = getattr(module, "evaluate_clustering", None)
        if not callable(original) or getattr(original, "_fixed50_wrapper", False):
            continue

        def make_wrapper(original_function):
            def fixed50_evaluate_clustering(adata, *args, **kwargs):
                result = original_function(adata, *args, **kwargs)
                if isinstance(result, dict):
                    result["metric_embedding"] = "X_pca"
                    result["metric_n_pcs"] = EVALUATION_N_PCS
                return result
            fixed50_evaluate_clustering._fixed50_wrapper = True
            return fixed50_evaluate_clustering

        setattr(module, "evaluate_clustering", make_wrapper(original))
        patched.append(module_name + ".evaluate_clustering")

    if not patched:
        raise RuntimeError(
            "No evaluation functions were found to patch. Check which module src.agent uses."
        )
    print("Fixed-50-PC evaluation patch applied to:", ", ".join(sorted(set(patched))))


# -------------------------
# Fixed experimental design
# -------------------------
N_REPEATED_RUNS = 8
LLM_SEED = 42
LEIDEN_SEED = 42
MAX_AGENT_ITERATIONS = 12
MODEL_NAME = "gpt-5"
DATASET_NAME = "PBMC3k"
CONDITION = "no_biology"
AGENT_VERSION = "v0.10-fixed-50pcs-evaluation-llm-seed42-repeatability"
INITIAL_PARAMETERS = {
    "n_neighbors": 15,
    "resolution": 1.0,
    "n_pcs": 30,
}
OUTPUT_ROOT = Path("experiments")
TEMPERATURE = 0.0
EVALUATION_N_PCS = 50



def configure_agent_for_this_run() -> None:
    """Configure the LLM client and agent budget without editing src files."""
    client = ChatOpenAI(
        model=MODEL_NAME,
        temperature=TEMPERATURE,
        seed=LLM_SEED,
    )
    agent_module.llm = client
    agent_module.structured_llm = client.with_structured_output(OptimizationDecision)
    agent_module.final_selection_llm = client.with_structured_output(FinalExperimentSelection)
    agent_module.MAX_ITERATIONS = MAX_AGENT_ITERATIONS


def _json_default(value):
    """Convert common NumPy and Path objects to JSON-compatible values."""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, default=_json_default)
        handle.write("\n")


def main() -> dict:
    configure_fixed_50pc_evaluation()
    configure_agent_for_this_run()

    if N_REPEATED_RUNS < 2:
        raise ValueError("N_REPEATED_RUNS must be at least 2 for a repeatability experiment.")
    if MAX_AGENT_ITERATIONS < 1:
        raise ValueError("MAX_AGENT_ITERATIONS must be at least 1.")

    run_id = datetime.now().strftime("llm_seed42_agent_repeatability_%Y%m%d_%H%M%S_%f")
    output_dir = OUTPUT_ROOT / run_id
    output_dir.mkdir(parents=True, exist_ok=False)

    started_at = time.time()
    successful_runs = []
    failed_runs = []

    print("Loading PBMC3k and running the project preprocessing pipeline...")
    pbmc_data = dl.load_pbmc3k()
    pbmc_data = prp.run_preprocessing_pipeline(pbmc_data)

    if "X_pca" not in pbmc_data.obsm:
        raise RuntimeError("Preprocessing did not create X_pca.")
    available_pcs = int(pbmc_data.obsm["X_pca"].shape[1]) #(usually (cell_number, pca_components))
    if available_pcs < EVALUATION_N_PCS:
        raise ValueError(
            f"Fixed evaluation requires {EVALUATION_N_PCS} PCs, but preprocessing created {available_pcs}."
        )
    cell_ids = pbmc_data.obs_names.astype(str).tolist()
    if len(set(cell_ids)) != len(cell_ids):
        raise ValueError("Preprocessed PBMC3k contains duplicate cell IDs.")

    run_config = {
        "run_id": run_id,
        "dataset": DATASET_NAME,
        "condition": CONDITION,
        "agent_version": AGENT_VERSION,
        "model": MODEL_NAME,
        "temperature": TEMPERATURE,
        "llm_seed": LLM_SEED,
        "llm_seed_note": "Best-effort reproducibility only; identical model outputs are not guaranteed.",
        "n_repeated_runs": N_REPEATED_RUNS,
        "leiden_seed_fixed_for_all_runs": LEIDEN_SEED,
        "max_completed_clustering_evaluations_per_run": MAX_AGENT_ITERATIONS,
        "initial_parameters": INITIAL_PARAMETERS,
        "n_cells": int(pbmc_data.n_obs),
        "n_genes_after_preprocessing": int(pbmc_data.n_vars),
        "cell_ids_in_order": cell_ids,
        "preprocessing": {
            "pipeline": "src.preprocessing_pipeline.run_preprocessing_pipeline",
            "n_pcs_available": available_pcs,
        },
        "metric_evaluation": {
            "embedding": "X_pca",
            "pc_selection": "Fixed first 50 PCs for every candidate",
            "evaluation_n_pcs": EVALUATION_N_PCS,
            "n_pcs_source": "Candidate clustering parameters recorded in adata.uns['clustering_params']",
            "logged_metric_fields": ["metric_embedding", "metric_n_pcs"],
            "comparability_note": (
                "Silhouette, Davies-Bouldin, and within-cluster dispersion "
                "are evaluated using the first 50 PCs for every candidate, "
                "independently of the candidate's n_pcs clustering parameter. "
                "This keeps the evaluation dimensionality fixed across candidates, "
                "while cluster assignments are generated using each candidate's "
                "selected n_pcs value.")
        },
        "label_alignment": {
            "cell_ids_saved_with_selected_labels": True,
            "cell_ids_saved_with_each_iteration_labels": True,
            "validation": (
                "Check label count and final AnnData observation order against the preprocessed "
                "cell IDs; the pipeline is expected to preserve observation order throughout."
            ),
        },
        "interpretation": (
            "This experiment tests repeatability of the full adaptive agent workflow while holding the "
            "configured LLM seed, Leiden seed, initial state, preprocessing, and evaluation setup fixed. "
            "It does not guarantee bitwise-identical results across API/backend changes."
        ),
    }
    _write_json(output_dir / "run_config.json", run_config)

    print(f"LLM: {MODEL_NAME}; configured seed={LLM_SEED} (best-effort)")
    print(f"Fixed Leiden seed: {LEIDEN_SEED}")
    print(f"Repeated runs: {N_REPEATED_RUNS}; maximum evaluations per run: {MAX_AGENT_ITERATIONS}")
    print(f"Metric evaluation: fixed first {EVALUATION_N_PCS} PCs for every candidate")
    print(f"Cells: {pbmc_data.n_obs}; genes after preprocessing: {pbmc_data.n_vars}")
    print(f"Output directory: {output_dir.resolve()}")
    print("\nWARNING: this script makes LLM API calls and may incur API costs.")

    for run_index in range(1, N_REPEATED_RUNS + 1):
        experiment_id = f"{run_id}_PBMC3k_AGENT_NO_BIOLOGY_REPEAT_{run_index:02d}_LSEED_{LEIDEN_SEED:02d}"
        print("\n" + "=" * 72)
        print(f"Starting repeat {run_index}/{N_REPEATED_RUNS}: {experiment_id}")
        print("=" * 72)

        experiment_log = create_experiment_log(
            experiment_id=experiment_id,
            dataset=DATASET_NAME,
            method="agentic",
            condition=CONDITION,
            agent_version=AGENT_VERSION,
            change="Without Biology Agent repeatability with fixed seeds and fixed-50-PC PCA metric evaluation"
                "to test repeatability of the full adaptive agent workflow.",
            reason_for_change=(
                "Runadaptive agent workflow without biology markers gene while keeping the configured LLM seed, "
                "Leiden seed, initial parameters, dataset, and preprocessing fixed. Evaluation "
                "metrics use the first 50 PCs for every candidate, independent of candidate clustering n_pcs."
            ),
            llm_seed=LLM_SEED,
            leiden_seed=LEIDEN_SEED,
            max_iterations=MAX_AGENT_ITERATIONS,
            run_index=run_index,
            initial_parameters=INITIAL_PARAMETERS,
        )

        state_run = {
            "messages": [],
            "adata": pbmc_data.copy(),
            "parameters": INITIAL_PARAMETERS.copy(),
            "condition": CONDITION,
            "dataset_context": PBMC3K_BIOLOGICAL_CONTEXT,
            "leiden_seed": LEIDEN_SEED,
            "metrics": {},
            "history": [],
            "cluster_assignments": {},
            "experiment_log": experiment_log,
            "iteration": 0,
            "decision": "continue",
            "reason": "",
            "evaluated_configs": [],
            "clustering_time": 0.0,
            "evaluation_time": 0.0,
            "llm_decision_time": 0.0,
            "selected_iteration": None,
            "best_experiment": None,
            "final_selection_reason": None,
            "final_selection_time": 0.0,
        }

        try:
            result_run = graph.invoke(state_run)
            save_experiment_log(result_run["experiment_log"], output_dir=str(output_dir))

            best = result_run.get("best_experiment")
            selected_iteration = result_run.get("selected_iteration")
            if best is None or selected_iteration is None:
                raise RuntimeError("Agent completed without selecting a best iteration.")

            result_cell_ids = result_run["adata"].obs_names.to_numpy(dtype=str)
            expected_cell_ids = pbmc_data.obs_names.to_numpy(dtype=str)
            if not np.array_equal(result_cell_ids, expected_cell_ids):
                raise ValueError("Output cell IDs/order differ from the preprocessed input.")

            labels_by_iteration = result_run.get("cluster_assignments", {})
            if selected_iteration not in labels_by_iteration:
                # State implementations may use stringified iteration keys; accept only exact equivalent.
                if str(selected_iteration) in labels_by_iteration:
                    selected_labels = labels_by_iteration[str(selected_iteration)]
                else:
                    raise RuntimeError(f"Selected iteration {selected_iteration} has no saved labels.")
            else:
                selected_labels = labels_by_iteration[selected_iteration]
            selected_labels = np.asarray(selected_labels, dtype=str).reshape(-1)
            if len(selected_labels) != len(expected_cell_ids):
                raise ValueError("Selected cluster labels do not match the cell count.")

            # Record the selected partition's cluster-size distribution during the run.
            # String keys keep the mapping JSON/CSV-friendly and stable across serializers.
            selected_cluster_sizes = {
                str(cluster): int(size)
                for cluster, size in sorted(
                    zip(*np.unique(selected_labels, return_counts=True)),
                    key=lambda item: str(item[0]),
                )
            }

            np.save(output_dir / f"{experiment_id}_labels.npy", selected_labels)
            np.save(output_dir / f"{experiment_id}_cell_ids.npy", expected_cell_ids)

            saved_iterations = []
            for iteration, iteration_labels in sorted(
                labels_by_iteration.items(), key=lambda item: int(item[0])
            ):
                iteration_labels = np.asarray(iteration_labels, dtype=str).reshape(-1)

                # cluster_assignments are captured from adata.obs["leiden"] in observation
                # order. We validate label count and the final AnnData cell order here;
                # the clustering pipeline should preserve observation order at every iteration.
                # Saving the expected IDs beside each label vector makes downstream alignment
                # explicit, but is not by itself proof of an intermediate reorder never occurring.
                if len(iteration_labels) != len(expected_cell_ids):
                    raise ValueError(
                        f"Iteration {iteration} labels ({len(iteration_labels)}) do not match "
                        f"the cell count ({len(expected_cell_ids)})."
                    )
                if not np.array_equal(
                    result_run["adata"].obs_names.to_numpy(dtype=str), expected_cell_ids
                ):
                    raise ValueError(
                        f"Iteration {iteration}: AnnData cell IDs/order differ from the input."
                    )

                iteration_number = int(iteration)
                labels_path = output_dir / f"{experiment_id}_ITER_{iteration_number:02d}_labels.npy"
                cell_ids_path = output_dir / f"{experiment_id}_ITER_{iteration_number:02d}_cell_ids.npy"
                np.save(labels_path, iteration_labels)
                # Save the cell order explicitly beside every iteration's labels.
                np.save(cell_ids_path, expected_cell_ids)
                saved_iterations.append({
                    "iteration": iteration_number,
                    "labels_file": labels_path.name,
                    "cell_ids_file": cell_ids_path.name,
                    "n_cells": int(len(iteration_labels)),
                    "n_clusters": int(len(np.unique(iteration_labels))),
                    "is_selected": iteration_number == int(selected_iteration),
                })

            run_record = {
                "experiment_id": experiment_id,
                "run_index": run_index,
                "leiden_seed": LEIDEN_SEED,
                "llm_seed": LLM_SEED,
                "selected_iteration": int(selected_iteration),
                "selected_parameters": best.get("parameters", {}),
                "selected_metrics": best.get("metrics", {}),
                "n_cells": int(len(expected_cell_ids)),
                "n_clusters": int(len(np.unique(selected_labels))),
                "selected_cluster_sizes": selected_cluster_sizes,
                "n_evaluated_iterations": len(saved_iterations),
                "saved_iterations": saved_iterations,
                "termination_reason": result_run.get("experiment_log", {}).get("termination_reason"),
                "status": "success",
            }
            successful_runs.append(run_record)

            print("SUCCESS")
            print("Selected iteration:", selected_iteration)
            print("Selected parameters:", run_record["selected_parameters"])
            print("Evaluated iterations:", len(saved_iterations))
            print("Clusters in selected partition:", run_record["n_clusters"])

        except Exception as exc:
            failed_record = {
                "experiment_id": experiment_id,
                "run_index": run_index,
                "leiden_seed": LEIDEN_SEED,
                "llm_seed": LLM_SEED,
                "status": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            failed_runs.append(failed_record)
            print(f"FAILED ({type(exc).__name__}): {exc}")
            print("Continuing to the next repeated run.")

    summary = {
        "run_id": run_id,
        "dataset": DATASET_NAME,
        "condition": CONDITION,
        "agent_version": AGENT_VERSION,
        "model": MODEL_NAME,
        "llm_seed": LLM_SEED,
        "llm_seed_best_effort_only": True,
        "leiden_seed_fixed": LEIDEN_SEED,
        "max_completed_clustering_evaluations_per_run": MAX_AGENT_ITERATIONS,
        "n_requested": N_REPEATED_RUNS,
        "n_successful": len(successful_runs),
        "n_failed": len(failed_runs),
        "elapsed_seconds": round(time.time() - started_at, 3),
        "successful_runs": successful_runs,
        "failed_runs": failed_runs,
    }
    _write_json(output_dir / "run_summary.json", summary)

    print("\n" + "=" * 72)
    print("REPEATABILITY EXPERIMENT SUMMARY")
    print("=" * 72)
    print(f"Successful runs: {len(successful_runs)}/{N_REPEATED_RUNS}")
    print(f"Failed runs: {len(failed_runs)}")
    print(f"Elapsed time: {summary['elapsed_seconds']} seconds")
    print(f"Results saved to: {output_dir.resolve()}")
    if failed_runs:
        print("\nFailed runs:")
        for record in failed_runs:
            print(
                f"  Repeat {record['run_index']}: {record['error_type']}: {record['error']}"
            )

    return {"output_dir": output_dir, "summary": summary}


if __name__ == "__main__":
    main()
