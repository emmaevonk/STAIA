# STAIA ADD NUCLEI functions
# Add Nuclei functions
> These functions split transcripts into nuclear and cytoplasmic compartments.
> They are NOT quality control functions and should NOT be used for filtering cells.

## STAIA.add_nuclei(sdata: spatialdata._core.spatialdata.SpatialData, path_xenium: str, label_id: str = 'label_id', cell_id: str = 'cell_id', shapes_layer: str = 'nucleus_boundaries_fixed')

Add nuclei inside the cells to a separate shape in the SpatialData object.

Parameters
----------
sdata: SpatialData
    SpatialData object containing spatial transcriptomic information.
path_xenium: str
    Path to the Xenium output of the segmentation file. Must contain `nucleus_boundaries.parquet`
label_id : str, default = "label_id"
    column in the Xenium parquet file shown the label IDs (unique per nuclei)
cell_id : str, default = "cell_id"
    Column in the parquet file showing the unique cell IDs
shapes_layer : str, default = "nucleus_boundaries_fixed"
    Shapes layer added to the sdata object containing the nucleus boundaries per nucleus in the cells

Returns
-------
sdata : sdata where a new shape which includes the nuclei in the cells has been added in shape
``nucleus_boundaries_fixed``.

## STAIA.get_adata_per_nucleus(sdata: spatialdata._core.spatialdata.SpatialData, table_layer: str = 'table', min_qv: float = 20.0)

Return per-nucleus transcript counts and a matching per-cell fiber AnnData (excluding nuclei information).

Uses the Xenium-provided ``overlaps_nucleus`` flag to identify nuclear
transcripts (consistent with XeniumRanger), then uses a spatial join
only to assign each nuclear transcript to a specific nucleus within its
cell. Applies the same filter (qv >= 20 by default) that
XeniumRanger uses internally, so counts are consistent with the official
Xenium output. Fiber counts are obtained by subtracting the per-nucleus
counts (summed to cell level) from the original per-cell counts.

Parameters
----------
sdata : SpatialData
    SpatialData object. Must contain:
    - sdata.shapes["nucleus_boundaries_fixed"]  (run STAIA.add_nuclei() first)
    - sdata.shapes["cell_boundaries"]
    - sdata.points["transcripts"]  with ``overlaps_nucleus`` and ``qv`` columns
    - sdata.tables[table_layer]
table_layer : str, default "table"
    Key of the per-cell table in ``sdata.tables``.
min_qv : float, default 20.0
    Minimum score threshold. 

Returns
-------
tuple[AnnData, AnnData]
    ``(adata_per_nucleus, adata_fibers)``

    - ``adata_per_nucleus``: one row per nucleus, with ``cell_id``,
      ``label_id``, ``area``, ``nuclear_counts``, ``in_cell``,
      ``nucleus_count``, and ``in_multinucleated_cell`` in ``.obs``.
      ``in_cell`` is True when the nucleus belongs to a segmented cell
      in the original adata table. ``in_multinucleated_cell`` is True
      when the parent cell has more than one nucleus, used as a proxy
      for muscle fiber nuclei in unannotated muscle biopsy data.
    - ``adata_fibers``: one row per cell, counts outside all nuclei
      (total counts minus nuclear counts), with ``cell_area``,
      ``nucleus_area``, ``cytoplasm_area``, ``cytoplasmic_counts``,
      ``nuc_area_fraction``, and ``cytoplasm_area_fraction`` in ``.obs``.

    Both are stored in ``sdata.tables`` as ``"adata_per_nucleus"``
    and ``"adata_fibers_per_nucleus"``.
