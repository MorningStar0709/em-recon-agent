---
name: em-segmentation-postprocess
description: Filter, merge, relabel, repair, and quality-control volume EM semantic or instance segmentation results, including small-object removal, boundary handling, connected-component cleanup, cross-block label fusion, black-region masking, and human-guided merge-error correction. Use after reconstruction or merging when labels require cleanup, repair, audit, or validation.
---

# EM Segmentation Postprocess

Preserve an unchanged input and produce an audit table for every transformation.

1. Inspect dtype, background, ignore labels, object count, sizes, and boundary contacts.
2. State the biological and voxel/physical-unit justification for filtering.
3. Apply ID remapping explicitly and save old-to-new mappings.
4. For cross-block merge, record pair scores, accepted mappings, conflicts, and unmatched IDs.
5. For human repair, preserve seed annotations and before/after object IDs.
6. Re-run label integrity checks after each operation.

Read `references/code-map.md`. Use `scripts/check_label_capacity.py` before export or ID offsetting.
