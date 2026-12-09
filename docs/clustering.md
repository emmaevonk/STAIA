# STAIA CLUSTERING functions

## STAIA.cluster(adata: anndata._core.anndata.AnnData, colors: list = ['leiden'], n_comps: int = 50, n_neighbors: int = 15, n_pcs: int = 30, color_map: str = 'viridis', palette: str | None = None, save: str | bool = False, random_state: int = 0, resolution: float = 0.3)

Compute UMAP clustering for specified columns. 

This function generates a UMAP clustering, computing PCA, neighbors and 
Leiden clustering if necessary using Scanpy. Optionally it generates
a UMAP containing specified columns to color by the user.

Parameters
----------
adata : AnnData
    Annotated data matrix containing spatial coordinates.
colors : list
    List of columns present in adata.obs to color the UMAP with.
n_comps : int, default 50
    Number of principal components to compute for the PCA.
n_neighbors : int, default 15
    Size of the local neighborhood used for manifold approximation.
n_pcs : int, default 30
    Amount of principal components to use when computing nearest
    neigbor.
color_map : str, default "viridis"
    Color map to use for continuous variables.
palette : str
    Palette used for the UMAP.
save : bool, default=False
    A boolean deciding whether or not the UMAP is being saved. 
    If the data is saved (so not False), provide the path to the 
    output directory.
random_state : int, default 0
    Random seed for reproducibility of the data.
resolution : float, default 0.3
    The Leiden resolution used for clustering. If Leiden clustering
    has already been performed on the data, this parameter can be ignored.

Returns
-------
AnnData
    AnnData object containing Leiden clustering, UMAP clustering and 
    neighbors.

Notes
-----
This function adds columns to adata.obs (leiden, pca, and umap).

Examples
--------
>>> cluster(adata, colors=["n_counts"], n_neighbors=10)

## STAIA.run_banksy(adata: anndata._core.anndata.AnnData, coord_keys: Tuple[str] = ('x_centroid', 'y_centroid', 'spatial'), resolutions: List[float] = [0.5, 1.0], pca_dims: List[int] = [20], lambda_list: List[float] = [0.2, 0.8], max_m: int = 1, nonspatial: bool = True, output_path: str = 'banksy_output')

Main pipeline.

Assumptions:
    - data is already log normalized (either by size or counts)
    - data is already filtered

Parameters
----------
adata : AnnData
    Annotated data matrix 
coord_keys : Tuple[str], default ("x_centroid", "y_centroid", "spatial")
    Coordinate keys present in adata.obsm
resolutions : List[float], default [0.5, 1.0]
    Leiden resolutions
pca_dims : List[int], default [20]
    Amount of dimensions used for the PCA.
lambda_list : List[float], default [0.2, 0.8]
    Lambda values used to generate BANKSY matrix
max_m : int, default 1
    Int value used to initialize BANKSY
output_path : str, default "banksy_output"
    File path to the BANKSY output.

Returns
-------
results_df, banksy_matrix
    Results of BANKSY

## STAIA.run_cellcharter(adata: anndata._core.anndata.AnnData, n_clusters: int = 18, output_dir: pathlib.Path | None = None, plot: bool = True, epoch: int = 20, library_key: str = 'sample', force_recompute: bool = False, accelerator='cpu')

End-to-end CellCharter pipeline for spatial domain identification.

Orchestrate the full analysis pipeline:
1. Dimensionality reduction via scVI and neighbor embedding aggregation
   (skipped if ``adata.obsm["X_cellcharter"]`` already exists — e.g. from
   a prior call to :func:`prepare_cellcharter` or :func:`stability_cellcharter` —
   unless ``force_recompute=True``)
2. Gaussian Mixture Model clustering into ``n_clusters`` spatial domains
3. Saving the annotated data matrix (AnnData) to disk

Parameters
----------
adata : AnnData
    Annotated data matrix containing raw gene expression counts and
    spatial coordinates. Must contain a ``sample_id`` column in 
    ``adata.obs`` to distinguish tissue sections.
n_clusters : int, default 18
    Number of spatial domains (GMM components) to identify. Use
    :func:`stability_cellcharter` beforehand to inform this choice.
output_dir : Path or None, optional
    Directory where outputs are saved. If ``None`` the ``.h5ad`` file
    is written to the current working directory and figures are not 
    saved to disk.
plot : bool, optional
    If ``True``, display the scVI training loss curve after model fitting
    (only relevant if ``X_cellcharter`` doesn't already exist, or if
    ``force_recompute=True``).
    Default is ``True``.
epoch: int, default 20
    Maximum number of training epochs. Only takes effect if
    ``X_cellcharter`` doesn't already exist or ``force_recompute=True``
    — otherwise it's silently unused, so a warning is printed if it
    differs from being applied.
library_key : str, default "sample"
    Column in ``adata.obs`` used to distinguish tissue sections or 
    samples. Same caveat as ``epoch`` above.
force_recompute : bool, default False
    If ``True``, always re-run scVI + neighbor aggregation even if
    ``adata.obsm["X_cellcharter"]`` already exists, using the ``epoch``
    and ``library_key`` given here.
accelerator : str, default "cpu"
    parameter showing either `gpu` or `cpu`

Returns
-------
None
    Results are saved to disk as ``adata_with_spatial_domains.h5ad``
    (gzip-compressed). The ``adata`` object is modified in-place with
    the following additions:
    - ``adata.obsm["X_scVI"]``: scVI latent representation (float32), if not already present
    - ``adata.obsp["spatial_connectivities"]``: spatial connectivity matrix, if not already present
    - ``adata.obsm["X_cellcharter"]``: aggregated neighbor embeddings, if not already present
    - ``adata.obs["spatial_domain"]``: predicted spatial domain labels

Notes
-----
- Global random seeds are fixed to ``12345`` via ``seed_everything`` for
reproducibility across runs.
- Scanpy's figure output directory is set to ``output_dir`` when provided.

Examples
--------
>>> prepare_cellcharter(adata)
>>> stability_cellcharter(adata, output_dir=Path("results/"))  # pick n_clusters from the plot
>>> run_cellcharter(adata, n_clusters=7, output_dir=Path("results/"))

## STAIA.stability_cellcharter(adata: anndata._core.anndata.AnnData, n_clusters: tuple[int] = (2, 10), max_runs: int = 10, convergence_tol: float = 0.01, output_dir: pathlib.Path = '')

Computes the stability graph of CellCharter, showing the clustering stability.

Parameters
----------
adata : AnnData
    Annotated data matrix containing CellCharter results — i.e.
    ``adata.obsm["X_cellcharter"]`` must already exist. Call
    :func:`prepare_cellcharter` (or :func:`run_cellcharter`, which calls
    it automatically) first.
n_clusters : tuple[int], default (2, 10)
    The amount of clusters checked (min, max).
max_runs : int, default 10
    Maximum number of repititions for each value of number of clusters.
convergence_tol : float, default 0.01
    Convergence tolerance for the clustering stability. If the Mean Absolute Percentage
    Error between consecutive iterations is below `convergence_tol` the algorithm stops
    at `max_runs`.
output_dir : Path or str, default ""
    Directory the stability plot is saved to. Coerced to a ``Path``
    internally and created if it doesn't exist yet.

Returns
-------
None

Notes
-----
The clustering stability plot is saved as 'clustering_stability_cellcharter.png'.

## STAIA.convert_sdata_adata(sdata: spatialdata._core.spatialdata.SpatialData | pathlib.Path, table_key: str = 'table', leiden_resolution: float = 1.0) -> anndata._core.anndata.AnnData

Extract an AnnData table from a SpatialData object.

Parameters
----------
sdata : SpatialData
    SpatialData object containing a table layer.
table_key : str, default="table"
    Key in ``sdata.tables`` containing the expression matrix.
leiden_resolution : float, default=0.3
    Resolution parameter for Leiden clustering.

Returns
-------
AnnData
    Copy of the selected table with Leiden cluster labels stored in
    ``adata.obs["leiden"]``.

Raises
------
KeyError
    If ``table_key`` is not present in ``sdata.tables``.

Notes
-----
This function performs the following steps:
1. Extract table from SpatialData
2. Compute PCA
3. Build neighbor graph
4. Run Leiden clustering

The original SpatialData object is not modified.

Examples
--------
>>> adata = convert_sdata_adata(sdata)
>>> adata.obs["leiden"].value_counts()

## STAIA.save_gp_dict(species='human', save_path='gp_dict', include_mebocost=True, gene_orthologs_mapping_file_path=None, overwrite=False)

Build the combined gene-program (GP) dictionary NicheCompass needs for training, from OmniPath (ligand-receptor), NicheNet (ligand-receptor target), and, optionally, MEBOCOST (metabolite-enzyme-sensor) interactions, and cache it to disk.

This is meant to be run once per species (it downloads and parses several fairly large reference databases), after which the resulting ``combined_gp_dict.json`` can just be loaded from disk every subsequent training run.

Parameters
----------
species : str, default "human"
    Species to build gene programs for. Passed through to all three
    extraction functions. NicheCompass / MEBOCOST support "human" and
    "mouse".
save_path : str, default "gp_dict"
    Directory in which all intermediate reference files (OmniPath /
    NicheNet networks, MEBOCOST tables) and the final
    ``combined_gp_dict.json`` are stored. Created if it doesn't exist.
include_mebocost : bool, default True
    Whether to additionally retrieve MEBOCOST metabolite-sensor gene
    programs. MEBOCOST doesn't ship its interaction tables with the
    `nichecompass` package, so this function downloads the four TSVs
    NicheCompass's own tutorials rely on directly from the
    NicheCompass GitHub repo (this is the manual `curl` step you'd
    otherwise have to run yourself, see ``_download_mebocost_files``
    below). If the download fails (e.g. no internet access in this
    environment) a warning is printed and MEBOCOST is skipped rather
    than raising, so OmniPath + NicheNet GPs are still produced.
gene_orthologs_mapping_file_path : str or None, default None
    Forwarded to ``extract_gp_dict_from_omnipath_lr_interactions``.
    Only needed if you want to map OmniPath interactions (human by
    default) onto a different species without native OmniPath
    coverage; leave as None for human/mouse.
overwrite : bool, default False
    If a ``combined_gp_dict.json`` already exists at ``save_path``,
    skip all extraction and just load and return it, unless
    ``overwrite=True``.

Returns
-------
dict
    The combined gene-program dictionary (also written to
    ``{save_path}/combined_gp_dict.json``).

Notes
-----
Requires the `nichecompass` package to be installed and importable.

## STAIA.niche_analysis_train(adata, gp_dict_path, sample_key='sample', output_dir='./artifacts', dataset_name='xenium_muscle', spatial_key='spatial', n_neighbors=4, radius_around=None, min_cells_around=0, conv_layer_encoder='gatv2conv', active_gp_thresh_ratio=0.01, cat_covariates_embeds_nums=3, n_epochs=400, n_epochs_all_gps=25, lr=0.001, lambda_edge_recon=500000.0, lambda_gene_expr_recon=300.0, lambda_l1_masked=0.0, lambda_l1_addon=30.0, edge_batch_size=4096, n_sampled_neighbors=4, use_cuda_if_available=False, cell_type_key=None, leiden_resolutions=None, spot_size=100, log_bayes_factor_thresh=2.3)

 Full NicheCompass pipeline for multiple Xenium samples.

 Builds per-sample spatial graphs (as disconnected components), loads a
 pre-saved GP dictionary, trains the model with sample-level batch
 correction, clusters niches at multiple resolutions, and saves everything.

 Parameters
 ----------
 adata : AnnData
     Combined AnnData with all samples. Raw counts in .X (not
     log-normalized). Spatial coordinates in obsm[spatial_key] as (x, y).
     Must have a sample identifier column in obs[sample_key].
 gp_dict_path : str
     Path to the pre-saved combined GP dictionary JSON file.
     Build this once with the GP building utilities and save with json.dump.
     See module docstring for how to create this file.
sample_key : str
     Column in adata.obs that identifies each sample. The function splits
     on this column and uses it for batch correction. Default: "sample".
 output_dir : str
     Root folder for all outputs (model, figures, CSVs).
 dataset_name : str
     Used to name subfolders inside output_dir.
 spatial_key : str
     Key in obsm containing (x, y) spatial coordinates.
 n_neighbors : int
     Number of spatial neighbors per cell. Authors recommend 4.
 radius_around : int or None
     If set, cells with fewer than min_cells_around neighbors within this
     radius are removed before graph construction. Set None to skip.
 min_cells_around : int
     Minimum neighbors within radius_around to keep a cell.
 conv_layer_encoder : str
     'gatv2conv' (recommended, better quality) or 'gcnconv' (faster).
 cat_covariates_embeds_nums : int
     Embedding dimension for the sample/batch covariate. Default 3.
 n_epochs : int
     Training epochs. 400 is the paper default.
 edge_batch_size : int
     Edges per training batch. Reduce if running out of GPU memory.
 cell_type_key : str, optional
     adata.obs column with cell type labels for composition plots.
 leiden_resolutions : list of float, optional
     Leiden resolutions to run. Defaults to [0.1, 0.2, ..., 1.0].
 log_bayes_factor_thresh : float
     Threshold for differential GP testing. 2.3 = 'strong evidence'.

 Returns
 -------
 model_folder_path : str
     Path to the saved model. Pass this to niche_analysis_load().
 adata : AnnData
     Combined AnnData with latent embedding and niche cluster labels
     for all samples.
 

## STAIA.niche_analysis_load(model_folder_path, output_dir='./artifacts', dataset_name='xenium_tissue', sample_key='sample', cell_type_key=None, leiden_resolutions=None, spot_size=100, log_bayes_factor_thresh=2.3)

 Load a previously trained NicheCompass model and its saved adata from
 disk, then re-run clustering and visualization. No retraining needed.

 The adata saved during training already contains all GP masks, the spatial
 graph, and the latent embedding, so the model architecture always matches
 the saved weights exactly. No new input data is required.

 You can freely change leiden_resolutions, cell_type_key, and
 log_bayes_factor_thresh between load runs without retraining.

 Parameters
 ----------
 model_folder_path : str
     Path to the saved model directory returned by niche_analysis_train().
     Must contain both the model weights and nichecompass_adata.h5ad.
 output_dir : str
     Root folder for figures and CSVs from this run.
 dataset_name : str
     Used to name figure subfolders inside output_dir.
sample_key : str
     Column in adata.obs that identifies each sample. Must match what
     was used during training. Default: "sample".
 cell_type_key : str, optional
     adata.obs column with cell type labels. Can be added after training —
     just add the column to the saved adata before calling this function.
 leiden_resolutions : list of float, optional
     Leiden resolutions to run. Can differ from the training run.
     Defaults to [0.1, 0.2, ..., 1.0].
 spot_size : int
     Spot size for sc.pl.spatial().
 log_bayes_factor_thresh : float
     Threshold for differential GP testing.

 Returns
 -------
 adata : AnnData
     AnnData with latent embedding and niche cluster labels.

 Notes
 -----
 To add cell type labels to the saved adata after training:
     adata = sc.read_h5ad("<model_folder>/nichecompass_adata.h5ad")
     adata.obs["cell_type"] = <your labels>
     adata.write_h5ad("<model_folder>/nichecompass_adata.h5ad")
     # Then call niche_analysis_load(..., cell_type_key="cell_type")
 
