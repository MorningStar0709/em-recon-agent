# Segmentation-evaluation capability map

- Treat evaluation as a data contract: align prediction and truth in shape, axis
  order, voxel size, offset, and ROI; record background, ignore labels, masks,
  and whether relabeling is applied.
- Use `references/metrics.md` to select and interpret VOI split and merge,
  Adapted Rand, object-level counts, precision, recall, and F-scores. Cleft and
  synaptic-partner evaluation require task-specific annotations.
- Validate the JSON evaluation plan with
  `scripts/validate_evaluation_plan.py` before running metrics. The validator
  checks required fields and a non-empty metric list; it does not execute the
  evaluation.
- For CREMI-compatible HDF5 inputs and annotations, use the public CREMI
  evaluation tooling when its metric definitions and label conventions match
  the task. Keep the tool version and parameters with the evaluation record.
- For prediction-only structural checks,
  `src/em_recon_agent/scripts/structure_auditor.py` aggregates
  connected-component statistics, topology, and uncertainty for an HDF5
  prediction. `src/em_recon_agent/scripts/topology_check.py` provides Euler
  characteristic and genus estimates for a 3D binary volume. These diagnostics
  do not replace reference-based accuracy metrics.
- `src/em_recon_agent/scripts/training_metrics_protocol.py` defines per-epoch
  training metrics and status records for monitored training runs. Use these
  records for training diagnostics, not as held-out segmentation quality.
- `src/em_recon_agent/scripts/distribution_plot.py` writes distribution
  histograms and CSV summaries for morphology or distance analyses. Record
  units, grouping, and sample identity with every summary.
- Save per-volume results and the aggregation method. Run identity and
  known-error sanity tests before evaluating a full dataset.
