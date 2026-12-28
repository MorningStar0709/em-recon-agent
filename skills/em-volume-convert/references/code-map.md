# Conversion capability map

- HDF5: require a dataset key, axis order, voxel size, offset, and dtype.
- TIFF stacks: require deterministic natural sorting and a missing-slice policy.
- PNG stacks: require channel semantics and a deterministic slice manifest.
- NPZ: require an array key and channel semantics.
- GZip: treat GZip as compression, not a self-describing array format; require
  shape, dtype, order, and endianness in a sidecar.
- CloudVolume: require layer type, resolution, voxel offset, volume size, chunk
  size, encoding, and scales.

Keep dataset-specific naming rules in recipes and share generic pairing,
validation, and provenance logic.
