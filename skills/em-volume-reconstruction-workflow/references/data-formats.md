# Data formats and project configuration

## Minimal project YAML

```yaml
project:
  id: sample-01
  work_dir: ./work/sample-01
input:
  path: ./data/sample/raw
  format: tiff-stack
  data_kind: image
  axis_order: zyx
  shape: [332, 15312, 14160]
  dtype: uint8
  voxel_size: [50, 10, 10]
  voxel_unit: nm
  offset: [0, 0, 0]
tiling:
  patch_size: [50, 2048, 2048]
  overlap: [10, 256, 256]
  boundary_mode: crop
prediction:
  data_kind: membrane_probability
  channels: [membrane]
reconstruction:
  method: multicut
  output_dtype: uint64
stages: [inspect, tile, infer, merge_prediction, reconstruct, validate]
execution:
  dry_run: true
  overwrite: false
```

Required input fields are `path`, `format`, `data_kind`, `axis_order`, `voxel_size`, `voxel_unit`, and `offset`. Shape and dtype may be discovered and then persisted.

## Data kinds

- `image`: raw/intensity image.
- `probability`: scalar probability; record range.
- `affinity`: multi-channel connectivity prediction; record channel offsets.
- `semantic_label`: class IDs; record class map and ignore ID.
- `instance_label`: object IDs; record background and dtype.
- `point_cloud`: physical or voxel coordinates; record units.
- `mesh`: vertices/faces; record coordinate frame.

## Conversion rules

- TIFF stacks need deterministic natural sorting and an explicit missing-slice policy.
- HDF5 needs a dataset key, axis order, voxel size, and offset.
- NPZ needs an array key and channel semantics.
- GZip does not describe array shape by itself; keep sidecar metadata.
- CloudVolume needs layer type, resolution, voxel offset, volume size, chunk size, encoding, and scales.
