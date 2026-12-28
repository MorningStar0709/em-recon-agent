# EPFL Hippocampus (Lucchi) data card — metadata card

- Dataset ID: `lucchi`
- Official source: <https://www.epfl.ch/labs/cvlab/data/data-em/>
- Organism/tissue: mouse CA1 hippocampus
- Imaging: FIB-SEM
- Primary annotation: mitochondria semantic masks
- Benchmark role: semantic segmentation and aggregate morphology statistics

This card refers to the original EPFL labels. **Lucchi++ is a separate
re-annotation and must have a distinct dataset/version ID.**

## Geometry and structure

- Full source volume stated by EPFL: `1065 × 2048 × 1536` voxels
- Physical extent: approximately `5 × 5 × 5 µm`
- Approximate isotropic voxel size: `5 × 5 × 5 nm`
- Annotated train/test subvolumes: 165 slices each, commonly represented as
  `[Z,Y,X] = [165,768,1024]`
- Delivery: multipage TIFF raw volumes and matching binary-mask TIFFs

## License status

EPFL says the data are publicly available but gives no standard license ID.
Record the license as `unknown`; do not assume redistribution permission.

## Download placement

```text
data/raw/lucchi/training.tif
data/raw/lucchi/training_groundtruth.tif
data/raw/lucchi/testing.tif
data/raw/lucchi/testing_groundtruth.tif
```

For registry-based acquisition, the four subvolume files are placed under
`data/raw/lucchi/original/` and the full unlabelled acquisition is stored as
`data/raw/lucchi/full-volume/volumedata.tif`.

## Source verification

Source assets verified on 2026-07-15:

- Full raw: `[1065,1536,2048]`, `uint8`, 3,353,674,357 bytes
- Train raw/label: `[165,768,1024]`, `uint8`; label values `{0,255}`
- Test raw/label: `[165,768,1024]`, `uint8`; label values `{0,255}`
- All TIFF stacks opened successfully and page counts matched Z dimensions.
- Full SHA-256 values are stored in `registry/datasets.json`.

## Boundaries

- Labels are semantic, not authoritative mitochondria instance identities.
- Connected components do not automatically represent biological organelles.
- These local subvolumes do not support population or causal claims.
- The dataset supports local segmentation evaluation and aggregate morphology
  statistics.

The original labels define the legacy comparison track. Lucchi++ is registered
separately and is the recommended primary annotation track.

