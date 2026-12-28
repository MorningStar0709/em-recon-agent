---
name: em-volume-tile
description: Tile, crop, index, and merge large volume electron microscopy datasets and model predictions with explicit patch sizes, overlap or halo, valid regions, boundary handling, and manifests. Use when splitting large volumes for inference, checking patch coverage, merging prediction patches, or diagnosing seams, missing blocks, duplicate blocks, and coordinate errors.
---

# EM Volume Tile

Use one manifest as the source of truth for both splitting and merging.

1. Resolve global shape and `zyx` axis convention.
2. Require patch size, overlap/halo, boundary policy, data kind, and filename scheme.
3. Generate a manifest with `scripts/create_patch_manifest.py` and inspect coverage.
4. Distinguish full patch bounds, valid output bounds, and halo.
5. Merge image/probability with crop or weighting; never apply that policy to instance IDs.
6. Verify every expected patch exists exactly once before merging.
7. Validate global output shape and inspect block boundaries.

Read `references/code-map.md` before adapting legacy split/merge functions.
