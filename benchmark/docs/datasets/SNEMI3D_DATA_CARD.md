# SNEMI3D data card — metadata card

- Dataset ID: `snemi3d`
- Official challenge: <https://snemi3d.grand-challenge.org/snemi3d/>
- Official archive: <https://zenodo.org/records/7142003>
- DOI: `10.5281/zenodo.7142003`
- Organism/tissue: mouse cortex
- Imaging: anisotropic serial-section SEM
- Primary annotation: dense 3D neurite instance IDs
- Benchmark role: neuron instance segmentation and continuity evaluation

## Geometry and structure

- Train raw: 100 slices of `1024 × 1024`
- Train labels: matching dense 3D instance-label TIFF
- Test raw: 100 slices of `1024 × 1024`
- Public test labels: unavailable to challenge participants
- Logical shape: `[Z,Y,X] = [100,1024,1024]`
- Voxel size: `[Z,Y,X] = [30,6,6] nm`
- Verified archive members:
  - `image/train-input.tif`: `[100,1024,1024]`, `uint8`
  - `image/test-input.tif`: `[100,1024,1024]`, `uint8`
  - `seg/train-labels.tif`: `[100,1024,1024]`, `uint16`, IDs `0–400`

## License and download

The official Zenodo record declares **CC BY 4.0**. Reuse and redistribution
require attribution.

Download `snemi.zip` and save it unchanged as `data/raw/snemi3d/snemi.zip`.
Verify the archive checksum before extraction. Zenodo publishes MD5:
`3d25a7025f66698f33c7850ace885939`.

## Archive verification

Archive verified on 2026-07-15:

- Exact bytes: `194608530`
- MD5: `3d25a7025f66698f33c7850ace885939` (matches Zenodo)
- SHA-256: `59b72d89e14ddd4b63c4ded7af92df55c30df70f73fc9fe1ce12ad0d3f1d316f`
- ZIP CRC: all members passed
- TIFF pages, shapes and dtypes: passed

## Boundaries

- Supports algorithmic evaluation and limited local structure statistics.
- Does not contain synapse or organelle labels.
- Test ground truth must remain evaluator-only.
- One labelled volume cannot establish population-level generalization.
