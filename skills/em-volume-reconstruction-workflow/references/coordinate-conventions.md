# Coordinate conventions

Use `zyx` for in-memory array indexing unless a reviewed tool requires otherwise. Use `xyz` for spatial coordinates, CloudVolume metadata, point clouds, and affine matrices. Convert explicitly at boundaries.

Never use `width`, `height`, `depth`, `row`, `line`, or `hang` without mapping them to named axes.

Record:

- stored axis order;
- array axis order;
- voxel size in the same order;
- global voxel offset;
- physical unit;
- transform direction (`source_to_target` or `target_to_source`).

For resampling:

- image/probability: linear interpolation is usually acceptable;
- semantic/instance label: nearest-neighbor only;
- instance labels may still require relabeling after resampling;
- compute target shape from physical extent, not independent rounded ratios.

For Neuroglancer, verify one landmark at the minimum corner and one near the maximum corner before accepting alignment.
