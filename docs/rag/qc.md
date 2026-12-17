# STAIA QC functions
# Quality Control (QC) functions
> Use these functions to filter low-quality cells, recommend thresholds, 
> and plot QC diagnostic metrics.

## STAIA.recommend_threshold(adata: anndata._core.anndata.AnnData, nmads: int = 3, min_genes_floor: int = 5, min_counts_floor: int = 10)

Suggest QC filtering thresholds using MAD-based outlier detection on QC metrics.

Computes thresholds per slide from the data itself, so it adapts
across samples without manual tuning. Call SpatioFlow.perform_quality_control() to 
perform the actual filtering.

Parameters
----------
adata : anndata.AnnData
    AnnData object (pre QC metrics calculation)
nmads : int, default 3
    Number of MADs away from median to set threshold.
    3 is the standard; lower = stricter filtering.
min_genes_floor : int, default 5
    Hard minimum for n_genes lower bound (prevents
    negative threshold on very sparse data).
min_counts_floor : int, default 10 
    Hard minimum for total_counts lower bound.

Returns
-------
thr : dict
    dict of the thresholds that need to be applied, containing:
        - min genes
        - max genes
        - min_counts
        - max_counts

## STAIA.perform_quality_control(adata: anndata._core.anndata.AnnData, thr: dict) -> anndata._core.anndata.AnnData

Filter cells based on QC thresholds.

Parameters
----------
thr : dict
    Dictionary containing:
    - min_genes
    - max_genes
    - min_counts
    - max_counts
adata : AnnData 
    Must contain:
    - total_counts
    - n_genes_by_counts (computed if missing)

Returns
-------
AnnData
    Filtered and normalized dataset.

Notes
-----
If cell_area is available, the density is computed and added to the AnnData object.

Applies:
- Library size normalization
- Log1p transformation

## STAIA.is_outlier(vec, nmads: int = 3, log: bool = False, direction: str = 'both') -> numpy.ndarray

Check if column in adata.obs has outliers.

This function detects extreme values in a numeric vector based on
deviations from the median. The MAD-based approach is robust to
skewed distributions and commonly used for quality control in
single-cell and spatial transcriptomics.

Parameters
----------
vec : adata.obs.column
    Column of adata.obs containing counts to check for outliers.
nmads : int, default 3
    Number of median absolute deviations used to define the
    outlier threshold.
log : bool, default=False
    Whether to apply log1p transformation before computing outliers.
    Recommended for count-based metrics.
direction : {"lower", "higher", "both"}, default="both"
    Direction of outlier detection:
    - "lower": values below the lower threshold
    - "higher": values above the upper threshold
    - "both": values outside the threshold range

Returns
-------
numpy.ndarray (bool)
    Boolean mask indicating outlier observations.

Notes
-----
Thresholds are defined as:

lower = median - nmads * MAD  
upper = median + nmads * MAD

This method is robust to heavy-tailed and non-normal distributions.

Examples
--------
>>> adata.obs["low_counts_outlier"] = is_outlier(
...     adata.obs["total_counts"],
...     nmads=3,
...     log=True,
...     direction="lower"
... )

## STAIA.detect_outlier(adata: anndata._core.anndata.AnnData) -> anndata._core.anndata.AnnData

Detect spatially local outliers based on total counts.

Uses nearest neighbors in spatial coordinates and computes a
robust z-score (median/MAD) within each neighborhood.

Parameters
----------
adata : AnnData
    Must contain:
    - ``adata.obs["total_counts"]``
    - spatial coordinates in ``adata.obsm["spatial"]``

Returns
-------
AnnData
    Same object with added columns:
    - ``log_total_counts``
    - ``log_total_counts_z``
    - ``log_total_counts_outliers``

Notes
-----
Useful for detecting local technical failures or tissue damage.

## STAIA.control_probes_codew(adata: anndata._core.anndata.AnnData) -> tuple[float, float]

Compute percentage of control probes and control codewords.

Parameters
----------
adata : Anndata
    Annotated data matrix used for computations.

Returns
-------
tuple of float
    (control_probe_percentage, control_codeword_percentage)

Notes
-----
Required columns:
- control_probe_counts
- control_codeword_counts
- total_counts

## STAIA.plot_qc_metrics(adata: anndata._core.anndata.AnnData, save: bool = True, output_path: str | None = None)

Generate standard QC diagnostic plots.

Plots include:
- Total counts per cell
- Genes per cell
- Nucleus-to-cell are ratio (if available)
- Log-transformed distributions
- Counts vs genes scatter

Parameters
----------
adata : AnnData
    Must contain total_counts and optionally area metrics.
save : bool, default True
    Save figure to visuals/cell_statistics.png
output_path : str, optional
    Output path, if not given, current working directory will be used.

Returns
-------
matplotlib.figure.Figure

## STAIA.plot_outliers(adata: anndata._core.anndata.AnnData, sample_id: str = 'cell_id', sample: Optional[str] = None, metric: str = 'detected', outliers: Optional[str] = None, point_size: float = 2, colors: Sequence[str] = ('white', 'black'), stroke: float = 1.0, coord_key: str = 'spatial', title: Optional[str] = None, figsize: Tuple[float, float] = (6, 6), legend: bool = False, ring_overlay: bool = True) -> matplotlib.figure.Figure

Visualize spatial distribution of a QC metric and highlight outliers.

Parameters
----------
adata : AnnData
    Must contain spatial coordinates in adata.obsm[coord_key] and 
    the specified metric in adata.obs[metric]
sample_id : str, default "cell_id"
    Column in adata.obs used to identify samples. If `sample_id` is
    set to 'all', all samples on the slide are shown.
sample : str or None
    Sample to plot. If None, the first sample is used.
metric : str
    Observation column used for color mapping.
outliers : str or None
    Boolean column indicating outlier cell/spots.
point_size : float, default 2
    Marker size.
colors : sequence of str
    Colors of defining the gradient colormap.
stroke : float, default 1.0
    Outline width for outline markers.
coord_key : str, default "spatial"
    Key in adata.obsm containing spatial coordinates.
legend : bool, default False
    Whether to display outlier legend.
ring_overlay : bool, default True
    Overlay outliers as red rings

Returns
-------
matplotlib.figure.Figure

Notes
-----
Useful for identifying spatial artifacts or low-quality regions. Also after filter, good
to check performance of filtering with this function.
