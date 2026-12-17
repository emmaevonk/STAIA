# STAIA METRICS functions

## STAIA.metrics(sdata: spatialdata._core.spatialdata.SpatialData) -> float

Compute basic spatial quality metrics.

This function evaluates:
1. Fraction of transcripts assigned to cells
2. Fraction of staining-positive pixels allocated to segmentation

Parameters
----------
sdata : SpatialData
    SpatialData object containing transcript points and morphology data

Returns
-------
tuple of float
    (assigned_transcripts_percentage, allocated_staining_percentage)

Notes
-----
This is a convenience wrapper around frac_transcripts() and 
staining_positive()

Examples
--------
>>> metrics(sdata)
(92.3, 85.7)

## STAIA.frac_transcripts(sdata: spatialdata._core.spatialdata.SpatialData, label_unassigned: str = 'UNASSIGNED', tran: str = 'transcripts') -> float

Compute fraction fo transcripts allocated.

This function calculates the percentage of transcripts allocated and 
looks at the amount of transcripts which are unnasigned.

Parameters
----------
sdata : SpatialData
    SpatialData object containing Xenium output containing 
    sdata.points["transcripts"].
label_unassigned : str, default "UNASSIGNED"
    The label assigned to unassigned transcripts.
tran : str, default "transcripts"
    Column name showing the transcripts in sdata.

Returns
-------
float
    Float containing information about the percentage of transcripts
    allocated.

Notes
-----
This function computes the fraction of unassigned reads, while not 
changing the original SpatialData object.

Examples
--------
>>> frac_transcripts(sdata)
92.34

## STAIA.staining_positive(sdata: spatialdata._core.spatialdata.SpatialData, channel: str = 'DAPI', allocation: str = 'cell') -> float

Computes the percentage of staining positive pixels allocated.

This function thresholds a morphology channel using Otsu's method and
calculates the fraction of positive pixels that fall within a segmentation
mask (e.g., cell boundaries).

Parameters
----------
sdata : SpatialData
    SpatialData object containing:
    - sdata.images["morphology_focus"]
    - sdata.labels["cell_lables"]
channel : str, default "ATP1A1/CD45/E-Cadherin"
    Channel name in the morphology image used for staining detection.
allocation : {"cell", "nucleus"}, default "cell"
    Segmentation mask used for allocation:
    - "cell": use cell segmentation
    - "nucleus": use nuclear segmentation (if available)

Returns
-------
float
    Percentage of staining-positive pixels allocated to the segmentation.

Raises
------
KeyError
    If required image or label layers are missing.
ValueError
    If the specified channel is not present. 

Notes
-----
Processing steps:
1. Extract highest-resolution image (scale0)
2. Apply Gaussian smoothing (sigma=1)
3. Compute Otsu threshold
4. Identify positive pixels
5. Measure overlap with segmentation mask

The SpatialData object is not modified.

Examples
--------
>>> staining_positive(sdata, channel="CD45)
87.12
