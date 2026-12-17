# STAIA SPATIAL functions

## STAIA.nhood_enrichment(adata: anndata._core.anndata.AnnData, cluster_key: str = 'leiden', show: bool = True, save: str | bool = False) -> matplotlib.figure.Figure

Compute and visualize neighborhood enrichment between clusters.

Neighborhood enrichment quantifies whether cells from specific clusters
are found in spatial proximity more or less often than expected by chance.

This function computes enrichment statistics using Squidpy and generates
a heatmap visualization.

Parameters
----------
adata : AnnData
    Annotated data matrix with spatial connectivity information.
    Spatial neighbors must be computed beforehand using 
    ``sq.gr.spatial_neighbors``
cluster_key : str, default "leiden"
    Column in adata.obs containing cluster labels.
show : bool, default True
    Whether to display the plot.
save : bool, default=False
    A boolean deciding whether or not the neighborhood enrichment is being saved. 
    If the data is saved (so not False), provide the path to the 
    output directory.

Returns
-------
matplotlib.figure.Figure
    Figure object containing the neighborhood enrichment heatmap.

Raises
------
KeyError
    If ``cluster_key`` is not found in adata.obs.
ValueError
    If spatial neighbors are missing.

Notes
-----
Results are stored in adata.uns["nhood_enrichment"]

Positive values indicate clusters that are spatially enriched together,
while negative values indicate spatial avoidance.

Examples
--------
>>> import squidpy as sq
>>> sq.gr.spatial_neighbors(adata)
>>> nhood_enrichment(adata, cluster_key="leiden", save=output_dir)

## STAIA.morans_score(adata: anndata._core.anndata.AnnData, n_perms: int = 100, coord_type: str = 'generic', delaunay: bool = True, top_n: int = 10, n_top_svgs: Optional[int] = 500, pval_threshold: float = 0.05) -> pandas.core.frame.DataFrame

Compute Moran's I spatial autocorrelation statistics.

Moran's I measures global spatial autocorrelation, indicating whether 
gene expression or features are spatially clustered, dispersed, or random.

Parameters
----------
adata : AnnData
    Annotated data matrix containing spatial coordinates.
n_perms : int, default 100
    Number of permutations used to assess significance.
coord_type : str, default "generic"
    Coordinate system type used for spatial nieghbor computation.
delaunay : bool, default True
    Whether to compute neighbors using Delaunay triangulation.
top_n : int, default 10
    Number of top features (by Moran's I) to return.
n_top_svgs : int or None, default 500
    Number of top genes to flag as spatially variable in adata.var.
    Prioritises FDR-significant genes (q < pval_threshold) first.
    If None, no flagging is performed.
pval_threshold : float, default 0.05
    FDR-corrected p-value cutoff used for SVG flagging.

Returns
-------
pandas.DataFrame
    Full Moran's I results table (all genes), sorted by I descending.

Notes
-----
Results are stored in:
- adata.uns["moranI"]                  — full results table
- adata.var["spatially_variable"]      — boolean SVG flag
- adata.var["morans_I"]                — Moran's I score per gene
- adata.var["morans_pval"]             — FDR-corrected p-value per gene

Examples
--------
>>> results = STAIA.morans_score(adata, n_perms=1000, top_n=20, n_top_svgs=300)
>>> results.head(10)
>>> adata.var[adata.var["spatially_variable"]]

## STAIA.svg_summary(adata: anndata._core.anndata.AnnData, top_n: int = 20) -> pandas.core.frame.DataFrame

Return a summary table of the top spatially variable genes.

Parameters
----------
adata : AnnData
    Must have been processed by morans_score().
top_n : int, default 20
    Number of top SVGs to include in the summary.

Returns
-------
pandas.DataFrame
    Table with columns: gene, morans_I, morans_pval, spatially_variable.

Examples
--------
>>> STAIA.svg_summary(adata, top_n=10)

## STAIA.plot_svgs(adata: anndata._core.anndata.AnnData, n_genes: int = 6, coord_key: str = 'spatial', layer: Optional[str] = None, ncols: int = 3, cmap: str = 'Reds', spot_size: float = 40, save: Optional[str] = None) -> None

Plot spatial expression maps for the top spatially variable genes.

Requires morans_score() to have been run first (so that
adata.var["spatially_variable"] and adata.var["morans_I"] exist).

Parameters
----------
adata : AnnData
    Annotated data matrix with spatial coordinates in adata.obsm[coord_key].
n_genes : int, default 6
    Number of top SVGs to plot.
coord_key : str, default "spatial"
    Key in adata.obsm where 2-D spatial coordinates are stored.
layer : str or None
    Expression layer to use. None uses adata.X.
ncols : int, default 3
    Number of columns in the plot grid.
cmap : str, default "Reds"
    Matplotlib colormap for expression values.
spot_size : float, default 40
    Scatter plot marker size.
save : str or None
    File path to save the figure (e.g. "svgs.png"). If None, only displays.

Examples
--------
>>> STAIA.morans_score(adata, n_top_svgs=300)
>>> STAIA.plot_spatially_variable_genes(adata, n_genes=9, ncols=3)

## STAIA.roi(adata: anndata._core.anndata.AnnData, x_min: float, x_max: float, y_min: float, y_max: float, spatial_key: str = 'spatial', copy: bool = True) -> anndata._core.anndata.AnnData

Subset an AnnData object to a spatial Region of Interest (ROI)
defined by a bounding box.

Parameters
----------
adata : AnnData
    Input AnnData object with spatial coordinates in adata.obsm['spatial']
x_min, x_max : float
    Horizontal bounds of the bounding box.
y_min, y_max : float
    Vertical bounds of the bounding box.
spatial_key : str, default "spatial"
    Key in adata.obsm where spatial coordinates are stored.
copy : bool, default True
    If True, return a copy of the subset. If False, return a view.

Returns
-------
AnnData
    AnnData object containing only cells within the bounding box.

Examples
--------
>>> adata = STAIA.roi(adata, x_min=0, x_max=200, y_min=0, y_min=300)
