---
name: em-morphology-analyze
description: Measure and visualize morphology from volume EM instance labels, including voxel count, physical volume, surface area, density, skeleton length, branch statistics, tubularity, grouped summaries, significance tests, and publication plots. Use when converting reconstructed objects into quantitative tables or figures with correct physical units and sample grouping.
---

# EM Morphology Analyze

1. Validate instance labels, voxel size/order, unit, ROI volume, and specimen grouping.
2. Generate object-level tables before plots.
3. Calculate physical measures from voxel geometry; never assume isotropy.
4. Separate biological replicates from technical patches.
5. Record filtering, transformations, statistical tests, and multiple-comparison correction.
6. Save tidy CSV/Parquet plus plot configuration and figure.

Read `references/code-map.md`. Use `scripts/voxel_volume.py` for a transparent volume calculation baseline.
