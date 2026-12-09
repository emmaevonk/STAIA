# STAIA PLOTTING functions

## STAIA.plot_image(adata: anndata._core.anndata.AnnData, colors: list = ['leiden'])

Plot spatial scatter colored by gene expression or metadata

Parameters
----------
adata : AnnData
    Annotated data matrix containing spatial coordinates in 
    adata.obsm["spatial"]
colors : list of str
    Features or observation columns used for coloring. 
    Examples: gene names, "leiden"

Returns
-------
matplotlib.figure.Figure
    Figure containing the spatial scatter plot.

Notes
-----
Wrapper around sq.pl.spatial_scatter

## STAIA.plot_labels(adata: anndata._core.anndata.AnnData, label: str = 'label')

This function plots the assigned labels to the samples on the same Xenium slide.

It also shows the unassigned cells, visualizating the quality of the assignment of
the samples.

Parameters
----------
adata : AnnData
    Annotated data matrix. Must contain ``adata.obsm["spatial"]``
label : str, default "label"
    Column name where the label is assigned. ``label`` is default.

Notes
-----
This is supposed to be used after performing the watershed segmentation and assigning
labels to samples with the classes of SpatialAPI.

## STAIA.plot_count_distr(adata: anndata._core.anndata.AnnData, samples: list[str], vline: int | None = None, zoom: int | None = None, sample_dataset: str = 'sample_dataset')

This function plots the distribution of counts between two datasets.
It shows one dataset in orange and the other in blue, with on the 
x-axis the total amount of counts.

Parameters 
----------
adata : AnnData
    Annotated data matrix containing two combined datasets.
samples : list[str]
    List of samples names present in the AnnData object.
vline : int, optional
    The vertical value line shown in the plot
zoom: int, optional
    The value on which to zoom in. 
sample_dataset : str, default "sample_dataset"
    Column in `adata.obs` showing the samples of the datasets. It can be a combination of the sample ID and the dataset ID.

## STAIA.dotplot(adata: anndata._core.anndata.AnnData, markers: list | None = None, cluster: str = 'leiden', n_genes: int = 5) -> matplotlib.figure.Figure

Generating dotplots showing markers and their expression in the cells.

This function generates a dotplot by utilizing the Scanpy module.

Parameters
----------
adata : AnnData
    Annotated data matrix. It must contain the ranked genes.
markers : list
    List of the markers shown in the dotplot.
cluster : str, default "leiden"
    Clusters shown in the dotplot.
n_genes : int, default 5
    Number of genes to show in the dotplot.

Returns
-------
matplotlib.figure.Figure
    The generated dotplot figure, so it can be saved or displayed
    by the caller (e.g. an agent).

Notes
------
sc.tl.rank_genes needs to be run first before calling this function.

## STAIA.composition_graph(adata: anndata._core.anndata.AnnData, condition: str = 'condition', composition_key: str = 'cell_type', output_path: str | None = None, show: bool = True, save: bool = False, plot_title: str = 'Composition per assigned treatment', legend_name: str = 'Cell type')

Generating a composition graph, showing
the fractions of a categorical label, e.g. cell types, niches, or clusters per condition.

Parameters
----------
adata : AnnData
    Annotated data matrix. It must contain the 
    counts in the data.
condition : str, default "condition"
    Column in `adata.obs` containing the conditions
    of the samples.
composition_key : str, default 'cell_type'
    Column in ``adata.obs`` containing the categorical labels whose
    fractions are computed, e.g. cell types, niches, or clusters.
output_path : str, default None
    An output path where to write the 
    resulting PNG file.
show : bool, default True 
    Show the cell type composition graph
save : bool, default False
    Boolean deciding whether or not to save
    the cell type composition graph separately.
plot_title : str, default "Composition per assigned treatment"
    Title shown on top of plot
legend_name : str, default "Cell type"
    Text shown above legend

## STAIA.rank_genes_group(adata: anndata._core.anndata.AnnData, res: float = 1) -> anndata._core.anndata.AnnData

Identify marker genes per Leiden cluster.

Parameters
----------
adata : AnnData
    Must contain adata.obs["leiden"].
res : float, default 0.3
    Resolution used for Leiden clustering

Returns
-------
matplotlib.figure.Figure

Notes
-----
Results stored in adata.uns["rank_genes_groups"].
Uses Wilcoxon rank-sum test.

## STAIA.cv_violin(data, genes, groupby=None, colors=None, *, layer=None, min_cells=10, zero_line=True, fill_alpha=0.35, ylabel='Coefficient of Variation', ax=None)

Violin + strip plot of per-group CVs for each gene.

Parameters
----------
data
    AnnData (CVs are computed with `groupby`) or a DataFrame with
    ``gene`` and ``cv`` columns, e.g. from :func:`compute_cv`.
genes
    List of genes, or ``{legend label: [genes]}`` to colour gene sets
    separately. Order sets the x-axis order.
colors
    One colour or a list (one per gene set). Defaults to the matplotlib
    colour cycle.
zero_line
    Draw a dashed line at 0; if False the y-axis starts at 0 instead.
