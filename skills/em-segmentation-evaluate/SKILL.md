---
name: em-segmentation-evaluate
description: Evaluate volume EM segmentation, cleft detection, synaptic partners, and instance reconstruction using CREMI-compatible I/O, VOI split and merge, Adapted Rand, object-level counts, precision, recall, and F-scores. Use when comparing predictions with ground truth, converting results for CREMI evaluation, selecting metrics, or producing a reproducible evaluation report.
---

# EM Segmentation Evaluate

1. Align prediction and truth in shape, axis order, resolution, offset, and ROI.
2. Record background, ignore labels, masks, and whether relabeling is applied.
3. Choose metrics based on task semantics, not availability alone.
4. Run a small identity and known-error sanity test before evaluating a full dataset.
5. Report VOI split and VOI merge separately; do not collapse their interpretation.
6. Save per-volume results and aggregation method.

Read `references/metrics.md` and `references/code-map.md`. Use `scripts/validate_evaluation_plan.py` before running metrics.
