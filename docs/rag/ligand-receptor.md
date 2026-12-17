# STAIA LIGAND-RECEPTOR functions

## STAIA.run_liana(adata: anndata._core.anndata.AnnData, cell_type_key: str = 'cell_type', spatial_key: str = 'spatial', resource_name: str = 'consensus', method: str = 'rank_aggregate', spatial: bool = True, local_name: str = 'cosine', n_perms: int = 500, expr_prop: float = 0.1, min_cells: int = 5, n_rings: int = 1, coord_type: str = 'grid', verbose: bool = False) -> Tuple[pandas.core.frame.DataFrame, Optional[anndata._core.anndata.AnnData]]

Run LIANA+ ligand-receptor inference on spatial or single-cell data.

When ``spatial=True``, two complementary analyses are performed:

1. **Global (cell-type level)** - scores every LR pair for every
   source → target cell-type combination using the spatial neighbourhood
   to restrict interactions to physically proximal cell types.

2. **Local (spot level)** - ``li.mt.bivariate`` computes per-spot
   spatially-weighted similarity scores for each LR pair, letting you
   pinpoint *where* in the tissue a given interaction is most active.

Parameters
----------
adata
    Preprocessed AnnData. ``adata.X`` should contain log-normalised counts.
    For spatial mode, ``adata.obsm[spatial_key]`` must hold (x, y) coords.
cell_type_key
    Column in ``adata.obs`` holding cell-type / cluster labels. E.g. Leiden clusters.
spatial_key
    Key in ``adata.obsm`` for spatial coordinates.
resource_name
    LR resource to use. Run ``li.rs.show_resources()`` to list options.
    Common choices: ``'consensus'``, ``'cellphonedb'``, ``'cellchat'``.
method
    Scoring method for global cell-type-level inference.
    ``'rank_aggregate'`` (default) combines eight methods into a consensus.
    Other options: ``'cellphonedb'``, ``'cellchat'``, ``'natmi'``,
    ``'logfc'``, ``'singlecellsignalr'``, ``'connectome'``.
    Note: ``'connectome'`` is the liana-py re-implementation of Raredon
    et al. (2021) and requires log-normalised counts in ``adata.X``.
spatial
    Build spatial neighbours and pass them to LIANA so that only
    spatially proximal cell-type pairs are tested.  Also runs the local
    bivariate scoring, which returns ``liana_local``.
local_name
    Local similarity metric for ``li.mt.bivariate``.
    Options: ``'cosine'`` (best in LIANA+ benchmarks), ``'morans'``,
    ``'pearson'``, ``'spearman'``.
n_perms
    Number of permutations for p-value calculation.
    Reduce to 100 for speed during development.
expr_prop
    Minimum proportion of cells in a cell type that must express a
    gene for it to be considered expressed in that type.
min_cells
    Cell types with fewer cells than this are dropped before analysis.
n_rings
    Rings of grid neighbours for Visium data (``coord_type='grid'``).
    Increase to 2 to widen the neighbourhood.
coord_type
    ``'grid'`` for Visium; ``'generic'`` for other ST platforms.
verbose
    Print progress messages.

Returns
-------
liana_global : pd.DataFrame
    Cell-type-level LR scores. Key columns:
        ``ligand``, ``receptor``, ``source``, ``target`` - the pair.
        ``aggregate_rank``- consensus rank (lower = more significant).
        ``cellphone_pvals`` - permutation p-value.
        ``lr_means`` - mean LR co-expression score.
liana_local : ad.AnnData or None
    Per-spot local scores (one variable per LR pair, one obs per spot).
    ``None`` when ``spatial=False``.
    Pass to ``plot_spatial_lr_scores()`` for tissue-level visualisation.

Examples
--------
>>> liana_global, liana_local = run_liana(
...     adata,
...     cell_type_key="cell_type",
...     spatial=True,
...     n_perms=100,
... )
>>> liana_global.sort_values("aggregate_rank").head(10)

## STAIA.plot_liana_dotplot(liana_global: pandas.core.frame.DataFrame, top_n: int = 20, source_groups: Optional[List[str]] = None, target_groups: Optional[List[str]] = None, figsize: Tuple[int, int] = (10, 8), save: Optional[str] = None) -> None

LIANA+ dot-plot of the top LR pairs.

Parameters
----------
liana_global
    DataFrame returned by ``run_liana()`` (first return value).
top_n
    Number of top interactions to display.
source_groups
    Show only these source cell types (``None`` = all).
target_groups
    Show only these target cell types (``None`` = all).
figsize
    Figure width and height in inches.
save
    File path to save the figure (e.g. ``'dotplot.pdf'``).

## STAIA.plot_spatial_lr_scores(adata: anndata._core.anndata.AnnData, liana_local: anndata._core.anndata.AnnData, lr_pair: Tuple[str, str], local_name: str = 'cosine', spot_size: int = 1, cmap: str = 'magma', figsize: Tuple[int, int] = (6, 5), save: Optional[str] = None) -> None

Overlay per-spot LR interaction scores on the tissue section.

Requires the ``liana_local`` AnnData returned by ``run_liana(spatial=True)``.

Parameters
----------
adata
    The original spatial AnnData (used for spatial coordinates).
liana_local
    AnnData of per-spot local scores returned by ``run_liana()``.
lr_pair
    ``(ligand, receptor)`` to visualise, e.g. ``("Vegfa", "Flt1")``.
    Gene names are case-sensitive.
local_name
    Label for the colour bar title (should match what was used in
    ``run_liana()``).
spot_size, cmap, figsize
    Passed to ``sc.pl.spatial``.
save
    File path to save the figure.

## STAIA.plot_liana_circle(liana_global: pandas.core.frame.DataFrame, cell_type_key: str, adata: anndata._core.anndata.AnnData, score_key: str = 'magnitude_rank', inverse_score: bool = True, top_n: int = 30, source_labels: Optional[List[str]] = None, target_labels: Optional[List[str]] = None, pivot_mode: str = 'mean', figure_size: Tuple[int, int] = (8, 8), save: Optional[str] = None) -> None

Circle plot showing cell-type communication network from LIANA+ results.

Parameters
----------
liana_global
    DataFrame returned by ``run_liana()`` (first return value).
cell_type_key
    The same groupby key used in ``run_liana()``, e.g. ``'cell_type'``.
    Must match a column in ``adata.obs`` so node colours can be assigned.
adata
    The AnnData object passed to ``run_liana()``.
score_key
    Column in ``liana_global`` to use as edge weight.
    ``'magnitude_rank'`` or ``'specificity_rank'``.
inverse_score
    Whether to invert the score with -log10. Set to ``True`` for rank
    columns so that lower ranks (= stronger interactions) map to larger
    edge weights.
top_n
    Number of top interactions to show as arrows.
source_labels
    Show only these source cell types (``None`` = all).
target_labels
    Show only these target cell types (``None`` = all).
pivot_mode
    ``'counts'`` (number of interactions) or ``'mean'`` (mean score).
figure_size
    Figure width and height in inches.
save
    File path to save the figure (e.g. ``'circle_plot.pdf'``).
