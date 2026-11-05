# Known-marker assessment of K=9 consensus partitions

## Scope
This phase compares predefined PBMC marker expression across the biology-informed and no-biology
K=9 consensus partitions. It does not rerun clustering, consensus construction, agent optimization,
or CellTypist prediction. Saved CellTypist predictions are used as reference evidence only.

## Inputs and validation
- Expression AnnData: `/Users/lola/Desktop/Agentic_Thesis_copy/thesis_notebooks_20261029/known_marker_assessment/pbmc3k_full_gene_log_normalized_with_consensus_labels.h5ad`
- Biology-informed labels: `/Users/lola/Desktop/Agentic_Thesis_copy/thesis_notebooks_20261029/consensus_analysis/biology_consensus_labels_k9.csv`
- No-biology labels: `/Users/lola/Desktop/Agentic_Thesis_copy/thesis_notebooks_20261029/consensus_analysis/no_biology_consensus_labels_k9.csv`
- Saved CellTypist predictions: `/Users/lola/Desktop/Agentic_Thesis_copy/thesis_notebooks_20261029/known_marker_assessment/celltypist_predicted_labels.csv`
- Cells: 2638; genes in AnnData: 13714
- Unique cell IDs: validated; both consensus label files and CellTypist predictions match AnnData cell IDs.
- Number of clusters: biology = 9; no-biology = 9 (expected K=9).
- Marker genes included: CD3D, CD3E, MS4A1, CD79A, CD74, NKG7, GNLY, PRF1, LYZ, LST1, S100A8, S100A9, FCER1A, CD1C, PPBP, PF4
- Marker genes absent and omitted: none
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
