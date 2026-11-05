import numpy as np
from sklearn.metrics import silhouette_score, davies_bouldin_score
import scanpy as sc


def get_cluster_summary(adata):
    """
    Return the number of cells in each Leiden cluster
    as a regular dictionary.
    """
    return (adata.obs["leiden"].value_counts().sort_index().to_dict())


def get_cluster_size_summary(adata):
    """
    Calculate summary statistics describing the cluster-size distribution.
    """

    cluster_sizes = get_cluster_summary(adata)

    total_cells = sum(cluster_sizes.values())
    largest_cluster_size = max(cluster_sizes.values())

    small_clusters = {cluster: size for cluster, size in cluster_sizes.items() if size < 50}

    return {
        "largest_cluster_size": largest_cluster_size,
        "largest_cluster_fraction": largest_cluster_size / total_cells,
        "number_of_small_clusters": len(small_clusters),
        "small_clusters": small_clusters,}


def get_number_of_clusters(adata):
    """
    Return the total number of Leiden clusters.
    """
    return adata.obs["leiden"].nunique()


def _get_evaluation_embedding(adata, embedding="X_pca", n_pcs=None):
    """Return an embedding, optionally restricted to its first n_pcs columns."""
    if embedding not in adata.obsm:
        raise KeyError(f"Embedding {embedding!r} not found in adata.obsm.")
    values = adata.obsm[embedding]
    if getattr(values, "ndim", None) != 2:
        raise ValueError(f"Embedding {embedding!r} must be a 2D array.")
    if n_pcs is None:
        return values
    if isinstance(n_pcs, bool) or not isinstance(n_pcs, int) or n_pcs < 1:
        raise ValueError("n_pcs must be a positive integer or None.")
    if values.shape[1] < n_pcs:
        raise ValueError(
            f"Requested {n_pcs} PCs for evaluation, but {embedding!r} contains "
            f"only {values.shape[1]} components."
        )
    return values[:, :n_pcs]


def calculate_silhouette_score(adata, embedding="X_pca", n_pcs=None):
    """Calculate silhouette score using the selected embedding dimensions."""
    from sklearn.metrics import silhouette_score

    labels = adata.obs["leiden"].astype(str).to_numpy()
    n_clusters = len(set(labels))
    if n_clusters < 2 or n_clusters >= len(labels):
        return float("nan")
    X = _get_evaluation_embedding(adata, embedding=embedding, n_pcs=n_pcs)
    return float(silhouette_score(X, labels))

def calculate_davies_bouldin_score(adata, embedding="X_pca", n_pcs=None):
    """Calculate Davies-Bouldin Index using the selected embedding dimensions."""
    from sklearn.metrics import davies_bouldin_score

    labels = adata.obs["leiden"].astype(str).to_numpy()
    if len(set(labels)) < 2:
        return float("nan")
    X = _get_evaluation_embedding(adata, embedding=embedding, n_pcs=n_pcs)
    return float(davies_bouldin_score(X, labels))

def calculate_wc_dispersion_score(adata, embedding="X_pca", n_pcs=None):
    """Calculate within-cluster dispersion using the selected embedding dimensions."""
    labels = adata.obs["leiden"].astype(str).to_numpy()
    X = _get_evaluation_embedding(adata, embedding=embedding, n_pcs=n_pcs)
    total = 0.0
    for cluster in sorted(set(labels)):
        cluster_X = X[labels == cluster]
        if len(cluster_X) == 0:
            continue
        centroid = cluster_X.mean(axis=0)
        total += float(((cluster_X - centroid) ** 2).sum())
    return float(total)

def get_cluster_marker_genes(
    adata,
    groupby="leiden",
    n_genes=5,):
    """
    Get the top marker genes for each cluster.
    """

    sc.tl.rank_genes_groups(
        adata,
        groupby=groupby,
        method="wilcoxon",
        n_genes=n_genes,)

    marker_genes = {}

    groups = adata.obs[groupby].cat.categories

    for cluster in groups:
        genes = sc.get.rank_genes_groups_df(adata, group=cluster,)["names"].head(n_genes).tolist()

        marker_genes[str(cluster)] = genes

    return marker_genes


def evaluate_clustering(adata, include_markers=False, evaluation_n_pcs=None):
    """Evaluate clustering with cluster summaries and optional fixed-PC metrics."""
    params = adata.uns.get("clustering_params", {})
    cluster_sizes = get_cluster_summary(adata)
    cluster_size_summary = get_cluster_size_summary(adata)

    metrics = {
        **params,
        "n_clusters": get_number_of_clusters(adata),
        "cluster_sizes": cluster_sizes,
        "largest_cluster_size": cluster_size_summary["largest_cluster_size"],
        "largest_cluster_fraction": cluster_size_summary["largest_cluster_fraction"],
        "number_of_small_clusters": cluster_size_summary["number_of_small_clusters"],
        "small_clusters": cluster_size_summary["small_clusters"],
        "silhouette_score": calculate_silhouette_score(
            adata, embedding="X_pca", n_pcs=evaluation_n_pcs
        ),
        "davies_bouldin_score": calculate_davies_bouldin_score(
            adata, embedding="X_pca", n_pcs=evaluation_n_pcs
        ),
        "wc_dispersion_score": calculate_wc_dispersion_score(
            adata, embedding="X_pca", n_pcs=evaluation_n_pcs
        ),
    }

    if evaluation_n_pcs is not None:
        metrics["metric_embedding"] = "X_pca"
        metrics["metric_n_pcs"] = int(evaluation_n_pcs)

    if include_markers:
        metrics["marker_genes"] = get_cluster_marker_genes(adata)

    return metrics
