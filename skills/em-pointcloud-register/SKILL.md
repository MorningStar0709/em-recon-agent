---
name: em-pointcloud-register
description: Convert volume EM voxel masks or meshes to point clouds, perform manual-initialized rigid or affine alignment and ICP refinement, transform meshes, and validate registration error. Use for spatial registration between EM volumes, point clouds, vessel structures, binary masks, or reconstructed meshes.
---

# EM Point Cloud Register

1. Declare source and target coordinate frames, axis order, unit, voxel size, and transform direction.
2. Downsample deterministically while retaining scale information.
3. Establish an initial transform before ICP when displacement is large.
4. Validate transformation matrices with `scripts/validate_transform.py`.
5. Report correspondence count, pre/post error, convergence, and overlap.
6. Save the 4x4 transform and its inverse with named direction.

Read `references/code-map.md`. Never apply a matrix whose direction is ambiguous.
