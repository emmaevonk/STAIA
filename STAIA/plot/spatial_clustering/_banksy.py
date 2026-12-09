import os
import warnings
import scanpy as sc
import numpy as np
import pandas as pd
import anndata as ad
import scipy.sparse as sp
import matplotlib.pyplot as plt
from spatialdata import SpatialData
from contextlib import contextmanager
from anndata import AnnData

from typing import List, Tuple, Optional
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    module=r"banksy(\..*)?",
)

from banksy.initialize_banksy import initialize_banksy
from banksy.embed_banksy import generate_banksy_matrix
from banksy.main import concatenate_all
from banksy_utils.umap_pca import pca_umap
from banksy.cluster_methods import run_Leiden_partition
from banksy.plot_banksy import plot_results


# NOTE: temporary fix - might change this later.
@contextmanager
def _lognorm_hvg():
    """
    Make the HVG step inside `_preprocess` work on log-normalized 
    data, and on small samples.
    """
    original = sc.pp.highly_variable_genes

    def patched(ad, *args, **kwargs):
        if kwargs.get("flavor") == "seurat_v3":
            kwargs["flavor"] = "seurat"
        if "n_top_genes" in kwargs:
            kwargs["n_top_genes"] = min(kwargs["n_top_genes"], ad.n_vars)
        return original(ad, *args, **kwargs)

    sc.pp.highly_variable_genes = patched
    try:
        yield
    finally:
        sc.pp.highly_variable_genes = original

def _check_lognorm(X) -> None:
    vals = X.data if sp.issparse(X) else np.asarray(X)
    if vals.size == 0:
        raise ValueError("Expression matrix is empty.")
    if np.isnan(vals).any() or vals.min() < 0:
        raise ValueError(
            "Matrix contains NaN or negative values (scaled data?). "
            "Pass the log-normalized layer via `layer=`."
        )
    sample = vals[: min(vals.size, 100_000)]
    if np.allclose(sample, np.round(sample)) and sample.max() > 20:
        warnings.warn(
            "Matrix looks like raw counts. BANKSY expects log-normalized data; "
            "pass the log-normalized layer via `layer=`.",
            stacklevel=3,
        )


def add_banksy(
    adata: AnnData,
    results_df: pd.DataFrame,
    lambda_param: float = 0.8,
    resolution: float = 1.0,
    key_added: str = "banksy_domain",
):
    """
    Add the BANKSY domains of one lambda / resolution combination to ``adata``.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix the domains are added to.
    results_df : pd.DataFrame
        First output of :func:`run_banksy`.
    lambda_param : float, default 0.8
        Lambda value to use. Must be in the ``lambda_list`` given to run_banksy.
    resolution : float, default 1.0
        Leiden resolution to use. Must be in the ``resolutions`` given to run_banksy.
    key_added : str, default "banksy_domain"
        Column in ``adata.obs`` where the domains are stored.

    Returns
    -------
    AnnData
        ``adata`` with the BANKSY domains in ``adata.obs[key_added]``.

    Examples
    --------
    >>> results_df, banksy_matrix = run_banksy(adata)
    >>> adata = add_banksy(adata, results_df, lambda_param=0.8, resolution=1.0)
    """
    spatial = results_df[results_df["decay"] != "nonspatial"]
    row = spatial[
        (spatial["lambda_param"].round(4) == round(lambda_param, 4))
        & (spatial["resolution"].round(4) == round(resolution, 4))
    ]
    if len(row) != 1:
        raise ValueError(
            f"No BANKSY run found for lambda_param={lambda_param}, resolution={resolution}. "
            f"Available lambdas: {sorted(spatial['lambda_param'].unique())}, "
            f"resolutions: {sorted(spatial['resolution'].unique())}."
        )
    row = row.iloc[0]

    labels = row["relabeled"] if "relabeled" in row.index else row["labels"]
    domains = pd.Series(labels.dense, index=row["adata"].obs_names).astype(str)
    adata.obs[key_added] = pd.Categorical(domains.reindex(adata.obs_names))

    print(f"Added {adata.obs[key_added].nunique()} BANKSY domains to adata.obs['{key_added}'] "
          f"(lambda={lambda_param}, resolution={resolution}).")

    return adata


def run_banksy(
        adata: AnnData,
        coord_keys: Tuple[str] = ("x_centroid", "y_centroid", "spatial"),
        resolutions: List[float] = [0.5, 1.0],
        pca_dims: List[int] = [20],
        lambda_list: List[float] = [0.2, 0.8],
        max_m: int = 1,
        nonspatial: bool = True,
        output_path: str = "banksy_output"
):
    """
    Main pipeline.
    
    Assumptions:
        - data is already log normalized (either by size or counts)
        - data is already filtered

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix 
    coord_keys : Tuple[str], default ("x_centroid", "y_centroid", "spatial")
        Coordinate keys present in adata.obsm
    resolutions : List[float], default [0.5, 1.0]
        Leiden resolutions
    pca_dims : List[int], default [20]
        Amount of dimensions used for the PCA.
    lambda_list : List[float], default [0.2, 0.8]
        Lambda values used to generate BANKSY matrix
    max_m : int, default 1
        Int value used to initialize BANKSY
    output_path : str, default "banksy_output"
        File path to the BANKSY output.

    Returns
    -------
    results_df, banksy_matrix
        Results of BANKSY
    """
    print("Please take into account that running the BANKSY algorithm can take " \
          "a while before finishing. Have patience... ")
    adata = _preprocess(adata)

    # initialize banksy
    banksy_dict = initialize_banksy(
        adata, 
        coord_keys=coord_keys,
        num_neighbours=15,
        nbr_weight_decay="scaled_gaussian",
        max_m=1,
        plt_edge_hist=True,
        plt_nbr_weights=True,
        plt_agf_angles=False,
        plt_theta=True
    )

    banksy_dict, banksy_matrix = generate_banksy_matrix(adata, banksy_dict, lambda_list, max_m)

    if nonspatial:
        banksy_dict["nonspatial"] = {
            0.0: {"adata": concatenate_all([adata.X], 0, adata=adata), }
        }

    pca_umap(banksy_dict,
            pca_dims = pca_dims,
            add_umap = True,
            plt_remaining_var = False,
        )

    results_df, max_num_labels = run_Leiden_partition(
        banksy_dict,
        resolutions,
        num_nn = 50,
        num_iterations = -1,
        partition_seed = 1234,
        match_labels = True,
    )

    c_map =  'tab20' # specify color map
    weights_graph =  banksy_dict['scaled_gaussian']['weights'][0]

    plot_results(
        results_df,
        weights_graph,
        c_map,
        match_labels = True,
        coord_keys = coord_keys,
        max_num_labels  =  max_num_labels, 
        save_path = os.path.join(output_path, 'tmp_png'),
        save_fig = True, # save the spatial map of all clusters
        save_seperate_fig = True, # save the figure of all clusters plotted seperately
    )
    return results_df, banksy_matrix

def _preprocess(
        adata: AnnData,
):
    # for now, we assume that the data has already been normalized
    # check if x_centroid and y_centroid are present in the data
    if "x_centroid" not in adata.obs:
        adata.obs['x_centroid'] = adata.obsm['spatial'][:, 0]
    if "y_centroid" not in adata.obs:
        adata.obs['y_centroid'] = adata.obsm['spatial'][:, 1]

    sc.pp.highly_variable_genes(adata, n_top_genes=2000, flavor="seurat_v3")
    # only keep highly variable genes in the data
    adata = adata[:, adata.var.highly_variable].copy()
    sc.pp.scale(adata, zero_center=False)
    return adata