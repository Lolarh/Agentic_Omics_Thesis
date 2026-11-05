import numpy as np
from sklearn.metrics import silhouette_score, davies_bouldin_score
import scanpy as sc


# Fixed evaluation dimensionality for historical-comparison experiments.
# This does NOT change the n_pcs used to construct the clustering graph.
EVALUATION_N_PCS = 50


def get_cluster_summary(adata):
    """Return the number of cells in each Leiden cluster as a dictionary."""
    return adata.obs["leiden"].value_counts().sort_index().to_dict()


def get_cluster_size_summary(adata):
    """Calculate summary statistics describing the cluster-size distribution."""
    cluster_sizes = get_cluster_summary(adata)
    total_cells = sum(cluster_sizes.values())
    largest_cluster_size = max(cluster_sizes.values())
    small_clusters = {
        cluster: size for cluster, size in cluster_sizes.items() if size < 50
    }
    return {
        "largest_cluster_size": largest_cluster_size,
        "largest_cluster_fraction": largest_cluster_size / total_cells,
        "number_of_small_clusters": len(small_clusters),
        "small_clusters": small_clusters,
    }


def get_number_of_clusters(adata):
    """Return the total number of Leiden clusters."""
    return adata.obs["leiden"].nunique()


def _get_fixed_evaluation_embedding(adata):
    """Return the first EVALUATION_N_PCS components of the stored PCA embedding."""
    if "X_pca" not in adata.obsm:
        raise KeyError("PCA embedding 'X_pca' was not found in adata.obsm.")

    X = adata.obsm["X_pca"]
    if X.ndim != 2:
        raise ValueError(f"Expected a 2D PCA embedding; got shape {X.shape}.")

    if X.shape[1] < EVALUATION_N_PCS:
        raise ValueError(
            f"Fixed evaluation requires {EVALUATION_N_PCS} PCs, "
            f"but X_pca contains only {X.shape[1]}."
        )

    return X[:, :EVALUATION_N_PCS]


def calculate_silhouette_score(adata):
    """Calculate the Silhouette Score using the fixed 50-PC evaluation space."""
    X = _get_fixed_evaluation_embedding(adata)
    return silhouette_score(X, adata.obs["leiden"])


def calculate_davies_bouldin_score(adata):
    """Calculate the Davies-Bouldin Index using the fixed 50-PC evaluation space."""
    X = _get_fixed_evaluation_embedding(adata)
    return davies_bouldin_score(X, adata.obs["leiden"])


def calculate_wc_dispersion_score(adata):
    """Calculate within-cluster dispersion in the fixed 50-PC evaluation space.

    Lower values indicate less within-cluster dispersion. Values depend on the
    dimensionality and scale of the embedding used.
    """
    X = _get_fixed_evaluation_embedding(adata)
    labels = adata.obs["leiden"].to_numpy()
    total_dispersion = 0.0

    for cluster in np.unique(labels):
        cluster_points = X[labels == cluster]
        centroid = cluster_points.mean(axis=0)
        squared_distances = np.sum((cluster_points - centroid) ** 2, axis=1)
        total_dispersion += np.sum(squared_distances)

    return float(total_dispersion)


def get_cluster_marker_genes(adata, groupby="leiden", n_genes=5):
    """Get the top marker genes for each cluster."""
    sc.tl.rank_genes_groups(
        adata,
        groupby=groupby,
        method="wilcoxon",
        n_genes=n_genes,
    )

    marker_genes = {}
    groups = adata.obs[groupby].cat.categories
    for cluster in groups:
        genes = (
            sc.get.rank_genes_groups_df(adata, group=cluster)["names"]
            .head(n_genes)
            .tolist()
        )
        marker_genes[str(cluster)] = genes

    return marker_genes


def evaluate_clustering(adata, include_markers=False):
    """Evaluate Leiden labels using the first 50 stored PCA components.

    Candidate clustering parameters are preserved in the output, but all three
    numeric evaluation metrics use the same fixed 50-PC space. This function
    does not modify the clustering or its graph.
    """
    params = adata.uns.get("clustering_params", {})
    cluster_size_summary = get_cluster_size_summary(adata)

    if include_markers:
        marker_genes = get_cluster_marker_genes(adata)
    else:
        marker_genes = None

    results = {
        **params,
        "n_clusters": get_number_of_clusters(adata),
        "cluster_sizes": get_cluster_summary(adata),
        "largest_cluster_size": cluster_size_summary["largest_cluster_size"],
        "largest_cluster_fraction": cluster_size_summary["largest_cluster_fraction"],
        "number_of_small_clusters": cluster_size_summary["number_of_small_clusters"],
        "small_clusters": cluster_size_summary["small_clusters"],
        "metric_embedding": "X_pca",
        "metric_n_pcs": EVALUATION_N_PCS,
        "silhouette_score": calculate_silhouette_score(adata),
        "davies_bouldin_score": calculate_davies_bouldin_score(adata),
        "wc_dispersion_score": calculate_wc_dispersion_score(adata),
    }

    if include_markers:
        results["marker_genes"] = marker_genes

    return results
