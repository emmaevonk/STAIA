# STAIA READ functions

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

## STAIA.read_data(xenium_path: str, output_path: str | None = None)

Read Xenium data into a SpatialData object.

This function loads spatial transcriptomics data from either:
- A raw Xenium output directory
- An existing SpatialData Zarr store

Parameters
----------
xenium_path : str or Path
    Path to:
    - Xenium output directory, or
    - Existing ``.zarr`` SpatialData store.
output_path : str or Path or None, default=None
    If provided, the loaded SpatialData object is written to this
    location as a Zarr store.

Returns
-------
SpatialData
    Loaded spatial dataset.

Notes
-----
- Xenium data are read using ``spatialdata_io.xenium``.
- If ``xenium_path`` ends with ``.zarr``, the dataset is loaded using
  ``read_zarr``.
- Writing to ``output_path`` overwrites existing data at that location.

Examples
--------
>>> sdata = read_data("xenium_run/")
>>> sdata = read_data("data.zarr")
>>> read_data("xenium_run/", output_path="processed.zarr")
