# STAIA ANNOTATION functions
annotate_celltypist(adata, model='Immune_All_Low.pkl', majority_voting=True, over_clustering=None, result_key='celltypist_cell_type', inplace=True)
Annotate cells using CellTypist (marker/classifier-based).

Does not require an external scRNA-seq reference — uses pre-trained models that ship with the package or can be downloaded automatically.

Parameters:	
adata (AnnData) – Spatial or single-cell AnnData object. adata.X should contain normalised, log1p-transformed counts (CellTypist normalises to 10,000 counts/cell internally if needed).
model (str, default: 'Immune_All_Low.pkl' ) – CellTypist model name or path to a local .pkl model file. Run celltypist.models.get_all_models() to list available models. Commonly used models: - "Immune_All_Low.pkl" – immune cells, fine-grained - "Immune_All_High.pkl" – immune cells, coarse - "Adult_Mouse_Gut.pkl" – mouse gut atlas
majority_voting (bool, default: True ) – Whether to refine predictions by majority voting within clusters. Recommended for spatial data. Requires a clustering column to be set in adata.obs (see over_clustering).
over_clustering (str, default: None ) – Column in adata.obs with cluster labels used for majority voting. If None, CellTypist performs its own over-clustering automatically.
result_key (str, default: 'celltypist_cell_type' ) – Column name written to adata.obs with the predicted cell types.
Returns:	
AnnData or None –
Examples:

>>> STAIA.annotate_celltypist(adata)
>>> adata.obs["celltypist_cell_type"]
Source code in STAIA/annotation/celltype_annotation.py
annotate_tangram(adata_sp, adata_sc, annotation_key, result_key='tangram_cell_type', mode='clusters', num_epochs=1000, device='cpu')
Annotate spatial data via Tangram optimal-transport cell-to-space mapping.

Requires a scRNA-seq reference with existing cell type labels. Tangram maps single cells onto spatial coordinates and transfers cell-type labels, producing per-spot cell type proportion estimates.

Parameters:	
adata_sp (AnnData) – Spatial AnnData object. Must have obsm["spatial"] with coordinates.
adata_sc (AnnData) – scRNA-seq reference AnnData with cell type labels in .obs.
annotation_key (str) – Column in adata_sc.obs containing cell type labels.
result_key (str, default: 'tangram_cell_type' ) – Prefix for columns written to adata_sp.obsm with cell type fractions (adata_sp.obsm[result_key]) and to adata_sp.obs with the most abundant cell type per spot (adata_sp.obs[result_key + "_dominant"]).
mode (str, default: 'clusters' ) – Tangram mapping mode: - "clusters" – maps cell-type clusters (faster, recommended) - "cells" – maps individual cells (more granular, slower)
num_epochs (int, default: 1000 ) – Number of optimisation epochs.
device (str, default: 'cpu' ) – "cpu" or "cuda" (if a GPU is available).
Returns:	
AnnData or None –
Examples:

>>> STAIA.annotate_tangram(adata_sp, adata_sc, annotation_key="cell_type")
>>> adata_sp.obs["tangram_cell_type_dominant"]
Source code in STAIA/annotation/celltype_annotation.py
annotate_tacco(adata_sp, adata_sc, annotation_key, result_key='tacco_cell_type', method='OT', counts_layer=None)
Annotate spatial spots with TACCO (Transfer of Annotations to Cells and their Combinations). Requires a scRNA-seq reference with existing cell type labels and raw counts.

Parameters:	
adata_sp (AnnData) – Spatial AnnData object. X (or counts_layer) must contain raw non-negative integer counts.
adata_sc (AnnData) – scRNA-seq reference AnnData with cell type labels in .obs.
annotation_key (str) – Column in adata_sc.obs containing cell type labels.
result_key (str, default: 'tacco_cell_type' ) – Key written to adata_sp.obsm with the compositional fractions and to adata_sp.obs for the dominant cell type per spot.
method (str, default: 'OT' ) – Annotation method passed to tc.tl.annotate.
counts_layer (str, default: None ) – Layer in adata_sp.layers holding raw integer counts (e.g. "counts" or "raw_counts"). If provided, a temporary view with that layer as .X is passed to TACCO, leaving the original object untouched. If None, .X is used directly.
Returns:	
AnnData –
Source code in STAIA/annotation/celltype_annotation.py
annotate_consensus(adata, obsm_keys=None, obs_keys=None, weights=None, strategy='weighted_average', result_key='consensus', min_methods=2, auto_detect=True)
Please note this function is still in development.

Build a consensus cell type annotation from multiple method outputs.

Reads per-spot cell type information already stored in adata.obsm (fraction/probability matrices) and/or adata.obs (dominant-label columns), and combines them into a single consensus call.

Parameters:	
adata (AnnData) – Spatial AnnData that has been annotated by one or more methods.
obsm_keys (dict, default: None ) – Mapping of {method_name: obsm_key} pointing to a (spots × cell_types) fraction DataFrame for each method. Example::
obsm_keys = {
    "celltypist": "celltypist_cell_type_prob_matrix",
    "my_method":  "my_method_fractions",
}
If None and auto_detect=True, all known and unknown fraction DataFrames in adata.obsm are used automatically.

obs_keys (dict, default: None ) – Mapping of {method_name: obs_column} for methods that only stored a single dominant label per spot in adata.obs. Example::
obs_keys = {
    "sctype":  "sctype_cell_type",
    "manual":  "manual_annotation",
}
These columns are one-hot encoded internally so they participate in all three consensus strategies on equal footing with fraction matrices. If None and auto_detect=True, obs columns ending in _cell_type or _dominant are picked up automatically.

weights (dict, default: None ) – Per-method weights for the "weighted_average" strategy. Keys must match those in obsm_keys / obs_keys. Missing keys default to 1.0. Weights are normalised internally. Ignored by "majority_vote" and "rank_aggregation".
strategy (('weighted_average', 'majority_vote', 'rank_aggregation'), default: "weighted_average" ) – How to combine method outputs:
"weighted_average" – weighted mean of fraction matrices. Best when methods produce calibrated probability outputs.
"majority_vote" – plurality vote on each method's dominant label. Best when you trust per-method calls over continuous scores.
"rank_aggregation" – Borda-count: ranks cell types per method per spot, then sums ranks. Robust to scale differences between methods.
result_key (str, default: 'consensus' ) – Prefix for output keys written to adata:
adata.obsm[f"{result_key}_fractions"]
adata.obs[f"{result_key}_cell_type"]
adata.obs[f"{result_key}_confidence"]
adata.obs[f"{result_key}_agreement"]
adata.uns[f"{result_key}_methods"]
adata.uns[f"{result_key}_strategy"]
min_methods (int, default: 2 ) – Minimum number of methods that must be found before attempting consensus. Raises ValueError if fewer are available.
auto_detect (bool, default: True ) – When obsm_keys and obs_keys are both None, automatically scan adata.obsm and adata.obs for annotation results. Set to False to require explicit keys.
Returns:	
AnnData – The input adata with consensus results written in place.
Raises:	
ValueError – If fewer than min_methods sources are found.
Examples:

Auto-detect everything (after running celltypist + tangram + tacco):

>>> STAIA.annotate_consensus(adata)
>>> adata.obs["consensus_cell_type"]
Use only specific obsm fraction matrices:

>>> STAIA.annotate_consensus(
...     adata,
...     obsm_keys={
...         "celltypist": "celltypist_cell_type_prob_matrix",
...         "tangram":    "tangram_cell_type",
...     },
... )
Mix fraction matrices with a custom obs column:

>>> STAIA.annotate_consensus(
...     adata,
...     obsm_keys={"tacco": "tacco_cell_type"},
...     obs_keys={"sctype": "sctype_cell_type"},
... )
Weight celltypist more heavily:

>>> STAIA.annotate_consensus(
...     adata,
...     weights={"celltypist": 2.0, "tangram": 1.0, "tacco": 1.0},
... )
Use majority vote with a custom result key:

>>> STAIA.annotate_consensus(adata, strategy="majority_vote", result_key="vote")
>>> adata.obs["vote_cell_type"]