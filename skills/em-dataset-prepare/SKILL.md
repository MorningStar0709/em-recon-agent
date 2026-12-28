---
name: em-dataset-prepare
description: Prepare volume electron microscopy training, validation, and inference datasets for nnUNet and large models, including image-label pairing, label conversion, patch extraction, case naming, train-validation splitting, and dataset manifests. Use when constructing model-ready EM datasets or auditing them for missing pairs, inconsistent metadata, class mappings, and data leakage.
---

# EM Dataset Prepare

1. Inventory source volumes and define image/label pairing rules.
2. Split by specimen or source volume before patch extraction to prevent leakage.
3. Declare class map, ignore label, channel semantics, axis order, voxel size, and target spacing.
4. Generate a manifest before copying or converting data.
5. Validate pairs with `scripts/check_dataset_manifest.py`.
6. Keep raw sources immutable and record every derived case.
7. Report class/instance distributions by split.

Read `references/code-map.md`. Do not assume numbered filenames represent independent biological samples.
