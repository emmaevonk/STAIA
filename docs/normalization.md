# STAIA NORMALIZATION functions

## STAIA.counts_normalized(adata: anndata._core.anndata.AnnData, target_sum: int = 10000.0)

This function normalizes the AnnData object by counts.

Parameters
----------
adata: AnnData
    Annotated data matrix which is not (yet) normalized
target_sum: int, default=1e4
    The target sum for the normalization

Returns
-------
    Annotated data matrix including normalized counts.

## STAIA.size_normalization(sdata: spatialdata._core.spatialdata.SpatialData, table_layer: str = 'table', shape_layer: str = 'cell_boundaries', cellsize_key: str = 'shapeSize', cell_id_col: str = 'cell_id', target_sum: float = 100.0, log1p: bool = True) -> anndata._core.anndata.AnnData

Size-normalize a SpatialData object by cell area, following the SPArrOW 
convention (GitHub: https://github.com/saeyslab/napari-sparrow/tree/main).

Parameters
----------
sdata: SpatialData
    SpatialData object containing spatial transcriptomic information.
table_layer: str, default "table"
    Table layer in the SpatialData object.
shape_layer: str, default "cell_boundaries"
    Shapes layer in the SpatialData object from where area is computed.
cellsize_key: str, default "shapeSize"
    Column name for the cell sizes (computed in this function).
cell_id_col: str, default "cell_ID"
    Column in object where cell IDs can be found.
target_sum: float, default 100.0
    Scaling factor after area normalization (SPArrOW uses 100).
log1p: bool, default True
    Whether to apply log1p transformation after normalization.

Returns
-------
AnnData with:
    - adata.layers['raw_counts']: counts before normalization
    - adata.layers['size_normalized']: size-normalized counts (before log1p)
    - adata.X: log1p-transformed size-normalized counts (if log1p is True)
