# STAIA PSEUDOBULK functions

## STAIA.pseudobulk(adata: anndata._core.anndata.AnnData, celltype: str = 'Macrophages', cond: list = ['HC', 'TEST'], save: bool = True, output_path: str | None = None, sample_col: str = 'sample_id', condition_col='condition', pb_dict: dict | None = None, celltype_col: str = 'cell_type', plot: bool = True, lfc_threshold: float = 0.25, padj_threshold: float = 0.05, layer: str = 'raw_counts')

Perform pseudobulk diferential expression analysis for a specific cell type.

This function:
1. Generates pseudobulk counts per sample
2. Selects a specified cell type
3. Run DESeq2 using treatments as the design factor
4. Identifies significantly differentially expressed genes

This module is built on top of PyDESeq2. PyDESeq2 performs its own filtering automatically (documentation can be found here: https://pydeseq2.readthedocs.io/en/stable/). 

Parameters
----------
adata : AnnData
    Annotated data matrix containing raw counts and metadata.
celltype : str, default "Macrophages"
    Cell type to analyze.
cond : list[str], default ["HC", "TEST"].
    Two treatment groups: [reference_condition, comparison_condition].
    LFC is computed as log2(comparison / reference), i.e. log2(TEST / HC).
save : bool, default True
    Whether to save the significant genes to a CSV file.
output_path : str or None, default None
    Path to save the CSV file.. If None, saves to the curent working directory
    with an automatically generated filename.
sample_col : str, default "sample_id"
    Column in annotated data matrix referring to the sample IDs in the data
condition_col : str, default "condition"
    Column in annotated data matrix referring to assigned labels of the samples.
pb_dict : dict, optional
    Pre-built pseudobulk dict from outside. If provided, ``layer`` is ignored
    since the pseudobulk aggregation has already been done.
plot : bool, default True
    A boolean deciding whether or not to plot the volcano plot.
lfc_threshold : float, default 0.25
    Minimum absolute log2 fold change for a gene to be considered significant
padj_threshold : float, default 0.05
    Maximum adjusted p-value for a gene to be considered significant
layer : str, default "raw_counts"
    Name of the layer in ``adata`` containing raw integer counts. Ignored if
    ``pb_dict`` is provided.

Returns
-------
pd.DataFrame
    Dataframe containing significant genes with:
    - ``padj`` < ``padj_threshold``
    - ``|log2FoldChange|`` > ``lfc_threshold``

Notes
-----
- Counts are converted to integers (required for DESeq2)
- The design formula is: ~ assigned_treatment
- PyDESeq2 is used as a Python implementation of DESeq2
- If save = True, results are written to disk

## STAIA.pseudobulk_per_condition(adata: anndata._core.anndata.AnnData, all_conditions: list, condition_col: str = 'label', sample_col: str = 'sample_id', celltype_col: str = 'cell_type', save: bool = True, output_path: str | None = None, lfc_threshold: float = 0.25, padj_threshold: float = 0.05, layer: str = 'raw_counts')

Perform pseudobulk differential expression analysis across all condition
pairs.

Iterates over every pairwise combination of the provided conditions,
subsets the data to the relevant samples, and runs pseudobulk DE analysis
(via ``pseudobulk``) for every celltype present in each subset. Results are
collected and optionally saved to disk.

Parameters
----------
adata : AnnData
    Annotated data matrix containing raw counts and metadata.
all_conditions : list of str
    List of condition labels to compare. All combinations are tested.
condition_col : str, default "label"
    Column in ``adata.obs`` containing the condition/treatment group labels.
    It must match values provided in ``all_conditions``.
sample_col : str, default "sample_id"
    Column in ``adata.obs`` identifying biological samples.
celltype_col : str, default "cell_type"
    Column in ``adata.obs`` specifying cell type annotations.
save : bool, default True
    Whether to save the significant genes to a CSV file.
output_path : str or None, default None
    Path to save the CSV file. If None, saves to the current working directory
    with an automatically generated filename.
lfc_threshold : float, default 0.25
    Minimum absolute log2 fold change for a gene to be considered significant.
    Passed to each ``pseudobulk`` call.
padj_threshold : float, default 0.05
    Maximum adjusted p-value for a gene to be considered significant.
    Passed to each ``pseudobulk`` call.
layer : str, default "raw_counts"
    Name of the layer in ``adata`` containing raw integer counts.
    Passed to each ``pseudobulk`` call.

Returns
-------
dict
    Nested dictionary with keys of the form ``(cell_type, "condA_vs_condB")``
    and values being DataFrames of significant DE genes (``padj`` <
    ``padj_threshold``, ``|log2FoldChange|`` > ``lfc_threshold``) for that
    cell type and comparison. Comparisons or cell types that fail or are
    skipped are excluded.

Notes
-----
- Comparisons are skipped if either condition has fewer than 2 samples,
  as DESeq2 requires biological replication.
- Results CSVs are saved to ``pseudobulk_results/{celltype}_{condA}_vs_{condB}.csv``
- Any cell type that raises an exception during DE analysis is skipped with a warning,
  allowing the remaining comparisons to proceed.
