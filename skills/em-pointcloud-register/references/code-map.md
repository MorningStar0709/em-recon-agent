# Registration capability map

- Convert voxel indices to physical coordinates before registration unless the
  algorithm explicitly operates in index space.
- Record landmark selection, transform direction, and inverse transform.
- Validate residuals on held-out landmarks.
- Keep mesh, point-cloud, and voxel coordinate conventions explicit.
