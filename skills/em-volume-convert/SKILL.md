---
name: em-volume-convert
description: Convert volume electron microscopy data among TIFF stacks, TIFF volumes, HDF5/H5, NPY, NPZ, GZip-backed arrays, CREMI files, and CloudVolume while preserving shape, axes, voxel size, offset, dtype, channel semantics, and label integrity. Use for format conversion, resampling, stack assembly, extraction, or conversion validation involving volume EM images, predictions, semantic labels, or instance labels.
---

# EM Volume Convert

Inspect the source before conversion. Require source/target format, data kind, axis order, voxel size, offset, dtype, dataset/array key, and output path.

1. Read `references/code-map.md` before selecting legacy logic.
2. Write a conversion plan and validate it with `scripts/validate_conversion_plan.py`.
3. Refuse in-place conversion by default.
4. Natural-sort TIFF slices and detect missing/duplicate indices.
5. Use linear interpolation only for image/probability; use nearest-neighbor for semantic or instance labels.
6. Preserve a sidecar manifest when the target format cannot store metadata.
7. Validate shape, dtype, range or label IDs, voxel size, offset, and representative slices after conversion.

Do not execute legacy scripts with embedded paths. Extract reviewed functions or pass all values through a parameterized wrapper.
