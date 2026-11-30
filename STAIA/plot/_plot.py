from matplotlib import pyplot as plt
import squidpy as sq
import scanpy as sc
import spatialdata as sd
import spatialdata_plot
import numpy as np
import pandas as pd
from scipy.sparse import sp
import seaborn as sns
from anndata import AnnData
from spatialdata import SpatialData
from matplotlib.lines import Line2D
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgba


"""
Visualization and exploratory analysis utilities for spatial transcriptomics.

This module provides plotting functions for:
- Spatial visualization
- Quality control distributions
- Dimensionality reduction
- Marker gene ranking
- Image exploration and cropping

Designed for AnnData and SpatialData objects
"""

def plot_image(
        adata: AnnData,
        colors: list = ["leiden"]
):
    """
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
    """
    sq.pl.spatial_scatter(
        adata,
        library_id="spatial",
        color=colors,
        shape=None,
        size=2,
        img=False,
        # dpi=500,
        # save="/exports/archive/hg-funcgenom-research/evonk/spatial_plot.png"
    )

def rank_genes_group(
        adata: AnnData,
        res: float = 1
) -> AnnData:
    """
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
    """
    if "leiden" not in adata.obs:
        print("Leiden clustering has not been performed yet. Adding 'Leiden' column...")
        sc.tl.leiden(adata, resolution=res, random_state=42)

    sc.tl.rank_genes_groups(
        adata,
        groupby="leiden",
        method="wilcoxon"
    )

    # Plot ranking of genes. Plot top 10 genes per cluster
    sc.pl.rank_genes_groups(adata, n_genes=10)
    return adata


def plot_labels(
    adata: AnnData,
    label: str = "label"
):
    """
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
    """
    # Extract coordinates and condition 
    coords = adata.obsm["spatial"]           

    adata.obs[label] = adata.obs[label].astype(str) # new 
    adata.obs[label] = adata.obs[label].where(
        adata.obs[label] != "nan", other=np.nan
    ) # new
    adata.obs[label] = adata.obs[label].astype("category")
    conditions = adata.obs[label]
    categories = conditions.cat.categories

    # Define colors
    palette = plt.cm.tab20.colors      
    color_map = {cat: palette[i] for i, cat in enumerate(categories)}
    default_color = (0.7, 0.7, 0.7, 1.0) # light grey
    colors = [
        color_map[c] if pd.notna(c) else default_color
        for c in conditions
    ]

    #  Compute figure size to match the data's aspect ratio
    x_range = coords[:, 0].max() - coords[:, 0].min()
    y_range = coords[:, 1].max() - coords[:, 1].min()
    aspect_ratio = y_range / x_range

    # Scale the image
    fig_width = 5
    fig, ax = plt.subplots(figsize=(fig_width, fig_width * aspect_ratio))

    # Scatter plot
    ax.scatter(
        coords[:, 0], coords[:, 1],
        c=colors,
        s=1.0,                              
        linewidths=0,
        rasterized=True,
    )

    # Flip axis to keep original coordinate system of Xenium
    ax.set_ylim(coords[:, 1].max(), coords[:, 1].min())
    
    # Equal aspect ratio so coordinates are not distorted
    ax.set_aspect("equal", adjustable="box")

    # Legend
    legend_handles = [
        Line2D([0], [0], marker="o", color="w",
            markerfacecolor=color_map[cat], markersize=8, label=cat)
        for cat in categories
    ]
    ax.legend(handles=legend_handles, title="Label",
            bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False)

    ax.set_title("Labels on Xenium grid")
    ax.set_xlabel("X (px)")
    ax.set_ylabel("Y (px)")

    plt.tight_layout()
    plt.show()

def plot_count_distr(
    adata : AnnData,
    samples : list[str],
    vline: int | None = None,
    zoom: int | None = None,
    sample_dataset : str = "sample_dataset",
):
    """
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
    """
    plt.figure(figsize=(8, 5))
    if sample_dataset not in adata.obs:
        print(f"{sample_dataset} is not present in the AnnData object. Try again.")
        return
    for s in samples:
        subset = adata.obs.loc[
            adata.obs[sample_dataset] == s, "total_counts"
        ]
        if zoom is not None:
            subset = subset[subset <= 10000]
        plt.hist(subset, bins=50, alpha=0.5, label=s)
        if vline is not None:
            plt.axvline(vline, color="red", linestyle="--", linewidth=2, label=f"{vline} counts")
        
        plt.xlabel("Total counts per cell")
        plt.ylabel("Frequency")
        if zoom is None:
            plt.title(f"Counts distribution")
        else:
            plt.title(f"Counts distribution (zoom ≤ {zoom} counts)")

# functions for generating violin plot

__all__ = ["compute_cv", "cv_violin"]


def compute_cv(adata, genes, groupby, layer=None, min_cells=10):
    """CV (std / mean) of each gene within each `groupby` category.

    Returns a long DataFrame with columns ``gene``, ``group`` and ``cv``.
    Use linear-scale values (counts or normalized), not log-transformed data.
    """
    X = adata[:, genes].layers[layer] if layer else adata[:, genes].X
    X = X.toarray() if issparse(X) else np.asarray(X)
    grouped = pd.DataFrame(X, columns=genes).groupby(
        adata.obs[groupby].to_numpy(), observed=True
    )
    cv = (grouped.std() / grouped.mean())[grouped.size() >= min_cells]
    return (
        cv.rename_axis("group").reset_index()
        .melt(id_vars="group", var_name="gene", value_name="cv")
        .replace([np.inf, -np.inf], np.nan).dropna()
    )


def cv_violin(
    data,
    genes,
    groupby=None,
    colors=None,
    *,
    layer=None,
    min_cells=10,
    zero_line=True,
    fill_alpha=0.35,
    ylabel="Coefficient of Variation",
    ax=None,
):
    """Violin + strip plot of per-group CVs for each gene.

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
    """
    sets = genes if isinstance(genes, dict) else {None: list(genes)}
    if colors is None:
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    elif isinstance(colors, str):
        colors = [colors]
    palette = {
        g: colors[i % len(colors)] for i, gs in enumerate(sets.values()) for g in gs
    }
    order = list(palette)

    df = data if isinstance(data, pd.DataFrame) else compute_cv(
        data, order, groupby, layer=layer, min_cells=min_cells
    )
    if ax is None:
        _, ax = plt.subplots(figsize=(0.45 * len(order) + 1.2, 4))

    kw = dict(data=df, x="gene", y="cv", order=order, hue="gene",
              palette=palette, legend=False, ax=ax)
    sns.violinplot(**kw, inner="quart", cut=2, density_norm="width", linewidth=1)
    for c in ax.collections:  # translucent fill, solid outline
        if isinstance(c, PolyCollection):
            rgb = c.get_facecolor()[0][:3]
            c.set(facecolor=to_rgba(rgb, fill_alpha), edgecolor=rgb)
    for line in ax.lines:  # dashed quartile lines in the violin's colour
        line.set(color=palette[order[round(np.mean(line.get_xdata()))]],
                 linestyle=(0, (3, 2)), linewidth=0.9)
    sns.stripplot(**kw, size=5, jitter=0.15, zorder=3)

    if zero_line:
        ax.axhline(0, color="black", linestyle=(0, (4, 3)), zorder=0)
    else:
        ax.set_ylim(bottom=0)
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(len(order)), order, rotation=45, ha="right",
                  rotation_mode="anchor", fontstyle="italic")
    sns.despine(ax=ax)

    labels = [lab for lab in sets if lab is not None]
    if labels:
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.12 * len(labels) * (hi - lo))  # room for legend
        handles = [Line2D([], [], marker="o", ls="", color=colors[i % len(colors)])
                   for i in range(len(labels))]
        leg = ax.legend(handles, labels, loc="upper left", frameon=False,
                        handletextpad=0.3)
        for txt, h in zip(leg.get_texts(), handles):
            txt.set_color(h.get_color())
    return ax
