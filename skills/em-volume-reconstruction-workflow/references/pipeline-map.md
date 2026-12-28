# Pipeline map

## Stage sequence

| Stage | Input | Output | Skill | Gate |
|---|---|---|---|---|
| Inspect | Any supported source | Inventory and metadata | workflow | Paths readable; kind/axis/voxel size resolved |
| Convert | TIFF/HDF5/NPY/NPZ/GZip/CloudVolume | Canonical volume | em-volume-convert | Shape, dtype, value/ID checks pass |
| Tile | Canonical volume | Patches and manifest | em-volume-tile | Coverage is complete; coordinates unique |
| Infer | Model-ready patches | Predictions | external model | Every expected patch has an output |
| Merge prediction | Prediction patches | Global probability/affinity | em-volume-tile | No missing blocks or spatial seams |
| Reconstruct | Probability/affinity/semantic label | Instance labels | em-instance-reconstruct | IDs valid; object statistics plausible |
| Merge instances | Instance patches/stacks | Global instances | postprocess/tile | Cross-block mapping and dtype verified |
| Postprocess | Instance/semantic labels | Cleaned labels | em-segmentation-postprocess | Removed/changed objects accounted for |
| Evaluate | Prediction and truth | Metrics | em-segmentation-evaluate | ROI, mask and resolution recorded |
| Analyze | Instances and metadata | Tables/plots | em-morphology-analyze | Physical units and sample grouping valid |
| Publish | Image and labels | Precomputed/mesh/view state | em-neuroglancer-publish | Coordinate alignment visually verified |

## Recommended first recipe

1. Inspect a small TIFF-stack ROI.
2. Tile it with a deterministic patch manifest.
3. Run external membrane inference.
4. Merge predictions with explicit overlap and boundary handling.
5. Reconstruct instances with watershed or multicut.
6. Merge instance blocks with validated ID mappings.
7. Validate IDs and boundaries.
8. Publish through a CloudVolume/Neuroglancer exporter.

Do not copy dataset-specific paths into the shared workflow.
