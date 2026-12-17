# STAIA ASSIGNMENT functions

## STAIA.detect_samples_watershed(df: 'pd.DataFrame', pixel_size_um: 'int' = 20, blur_sigma: 'int' = 3, closing_radius: 'int' = 5, erosion_radius: 'int' = 30, min_cells: 'int' = 500)

Detect spatial samples using grid-based watershed segmentation.

This function converts spatial cell coordinates into a 2D density grid,
performing smoothing and morphological preprocessing, and then applies 
watershed segmentation to identify spatially separated samples.
Cells are assigned to segmented regions and small regions are filtered
based on a minimum cell count threshold.

Parameters
----------
df : pd.DataFrame
    Input dataframe containing cell coordinates (x/y)

pixel_size_um : int, default=20
    Pixel size of the intermediate spatial grid in micrometers.
    Larger values produce a coarser grid and faster processing but
    may reduce segmentation resolution.

blur_sigma : int, default=3
    Standard deviation of the Gaussian filter applied to the density
    grid. Controls smoothing of the spatial density map.

closing_radius : int, default=5
    Radius of the morphological closing operation used to fill small
    gaps in the binary mask.

erosion_radius : int, default=30
    Radius of the morphological erosion used to generate seed regions
    for watershed segmentation. Larger values enforce stronger separation 
    between nearby samples.

min_cells : int, default=500
    Minimum number of cells required for a segmented region to be considered
    a valid sample. Regions with fewer cells are laballed as noise.

Returns
-------
final_labels : numpy.ndarray
    Array of length ``len(df)`` assigning a sample ID to each cell.
    Valid samples are labeled with consecutive integers starting
    from 0. Cells not assigned to a valid region are labeled ``-1``.

labeled_image : numpy.ndarray
    2D watershed segmentation mask where each pixel contains the
    watershed component label.

x_min : float
    Minimum x-coordinate of the spatial domain. Useful for mapping
    between grid coordinates and original spatial coordinates.

y_min : float
    Minimum y-coordinate of the spatial domain.

pixel_size_um : int
    Pixel size used for the spatial grid. Required for converting
    between grid indices and real-world coordinates.

Notes
-----
- The algorithm assumes spatially separated samples with clear
  density gaps between them.
- The erosion step is critical for separating adjacent samples
  and may require tuning depending on sample spacing.
- Grid resolution (``pixel_size_um``) and smoothing (``blur_sigma``)
  strongly influence segmentation quality.

The workflow follows these steps:
1. Convert x/y cell coordinates into a coarse pixel grid
2. Smooth the grid using a Gaussian filter to create a density map
3. Threshold the density map to obtain a binary mask
4. Apply morphological closing and hole filling to clean the mask.
5. Erode the mask to create seed regions separating nearby samples
6. Use distance transform + watershed to segment individual samples.
7. Assign each cell to a segmented region.
8. Remove regions containing fewer than the minimum amount of cells defined.

## STAIA.run_watershed(adata: 'AnnData', output_dir: 'str', pixel_size_um: 'int' = 20, blur_sigma: 'int' = 3, closing_radius: 'int' = 5, erosion_radius: 'int' = 30, min_cells: 'int' = 500)

Run the watershed segmentation.

Parameters
----------
adata : str
    Annotated data matrix containing x and y coordinates.
output_dir : str
    Path to the desired output directory.
pixel_size_um : int, default=20
    Pixel size of the intermediate spatial grid in micrometers.
    Larger values produce a coarser grid and faster processing but
    may reduce segmentation resolution.

blur_sigma : int, default=3
    Standard deviation of the Gaussian filter applied to the density
    grid. Controls smoothing of the spatial density map.

closing_radius : int, default=5
    Radius of the morphological closing operation used to fill small
    gaps in the binary mask.

erosion_radius : int, default=30
    Radius of the morphological erosion used to generate seed regions
    for watershed segmentation. Larger values enforce stronger separation 
    between nearby samples.

min_cells : int, default=500
    Minimum number of cells required for a segmented region to be considered
    a valid sample. Regions with fewer cells are laballed as noise.


Returns
-------
df_test : pandas.DataFrame
    Dataframe containing new cell labels after watershed.

Notes
-----
X and Y coordinates of the centroids should be present in adata.obs.
This can be obtained by running:
- `adata.obs['centroid_x'] = adata.obsm['spatial'][:, 0]`
- `adata.obs['centroid_y'] = adata.obsm['spatial'][:, 1]`

The algorithm will recognize these variations of the coordinate names in 
adata.obs: centroid_x, x, X, x_centroid, x_location
