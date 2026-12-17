import os
from matplotlib import pyplot as plt
import seaborn as sns
import squidpy as sq
import scanpy as sc
import spatialdata as sd
import spatialdata_plot
from spatialdata import SpatialData
from anndata import AnnData


def dotplot(
    adata: AnnData,
    markers: list | None = None,
    cluster: str = 'leiden',
    n_genes: int = 5
) -> plt.Figure:
    """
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
    """

    if "rank_genes_groups" not in adata.uns:
        if "leiden" not in adata.obs:
            sc.tl.leiden(adata, resolution=res, random_state=42)

        sc.tl.rank_genes_groups(
            adata,
            groupby="leiden",
            method="wilcoxon"
        )

    if markers is None:
        plot = sc.pl.rank_genes_groups_dotplot(
            adata,
            n_genes=n_genes,
            show=False,
            return_fig=True,
        )
    else:
        plot = sc.pl.dotplot(
            adata,
            var_names=markers,
            groupby=cluster,
            use_raw=False,
            show=False,
            return_fig=True,
        )

    # DotPlot objects are lazy — this actually builds the axes/figure
    plot.make_figure()
    fig = plot.fig

    return fig

def composition_graph(
        adata: AnnData,
        condition: str = "condition",
        composition_key: str = 'cell_type',
        output_path: str | None = None,
        show: bool = True,
        save: bool = False,
        plot_title: str ="Composition per assigned treatment",
        legend_name : str = "Cell type",
        cmap: str = "tab20",
):
    """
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
    cmap : str, default "tab20"
        Name of a matplotlib colormap used to color the categories.
        
    """
    composition_counts = adata.obs.groupby([condition, composition_key]).size().reset_index(name='count')
    composition_counts['fraction'] = composition_counts.groupby(condition)['count'].transform(lambda x: x / x.sum())

    # Plot stacked bar chart
    plot_df = composition_counts.pivot(index=condition, columns=composition_key, values='fraction').fillna(0)

    n = plot_df.shape[1]
    colormap = plt.get_cmap(cmap)
    if hasattr(colormap, "colors") and n <= len(colormap.colors):
        colors = colormap.colors[:n]  # qualitative maps (tab10, tab20, Set3, ...)
    else:
        colors = [colormap(i) for i in np.linspace(0, 1, n)]  # continuous maps, or more categories than colors

    plot_df.plot(kind='bar', stacked=True, figsize=(8, 5), color=colors)

    # plot_df.plot(kind='bar', stacked=True, figsize=(8,5))
    plt.ylabel('Fraction of cells')
    plt.title(plot_title)
    if show:
        plt.legend(title=legend_name, bbox_to_anchor=(1.05, 1))
        plt.tight_layout()
        plt.show()
    if save:
        plt.tight_layout()
        if output_path is None:
            output_path = os.path.join(os.getcwd(), "composition.png")
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"The composition figure is saved in the current running directory: {output_path}")