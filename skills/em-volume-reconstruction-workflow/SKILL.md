---
name: em-volume-reconstruction-workflow
description: Orchestrate reproducible computational reconstruction workflows for volume electron microscopy, including input inspection, format conversion, tiling, model-output interpretation, instance reconstruction, cross-block merging, postprocessing, evaluation, morphology analysis, and Neuroglancer publication. Use when an agent must plan, configure, validate, run, resume, or document an end-to-end volume EM reconstruction task, especially when coordinating the sibling em-* skills and reviewed external tools.
---

# EM Volume Reconstruction Workflow

Treat external legacy code as read-only reference material. Never modify or execute a legacy script until its paths, inputs, outputs, axis conventions, dtype, and side effects have been reviewed.

## Core workflow

1. Clarify the reconstruction target and expected final artifact.
2. Inspect every input with `scripts/inspect_volume.py`; do not infer axis order or voxel size from array shape.
3. Create a project YAML from `references/data-formats.md` and validate it with `scripts/validate_config.py`.
4. Select stages using `references/pipeline-map.md` and delegate stage details to the matching sibling Skill.
5. Produce a dry-run plan with `scripts/run_pipeline.py`. Review all read/write paths before execution.
6. Execute only parameterized, reviewed commands. Do not run a legacy `__main__` block merely because its filename matches the task.
7. Validate each stage before advancing. For labels, run `scripts/inspect_labels.py` and check dtype capacity, background, ID range, and object count.
8. Save the final configuration, manifest, command log, software versions, input/output summaries, and validation results together.

## Required decisions

Resolve these fields before any mutating computation:

- `data_kind`: image, probability, affinity, semantic_label, instance_label, point_cloud, or mesh.
- Stored `axis_order` and internal working axis order.
- `voxel_size` with explicit unit and global `offset`.
- Target structure and prediction-channel semantics.
- Patch size, halo/overlap, and boundary policy for tiled work.
- Reconstruction method and thresholds.
- Output dtype and expected maximum instance ID.
- Resume/overwrite policy and available disk space.

If a field cannot be discovered safely, stop before the affected stage and ask for it.

## Stage routing

- Format and metadata conversion: use `em-volume-convert`.
- Patch generation and result merging: use `em-volume-tile`.
- Membrane/affinity/semantic prediction to instances: use `em-instance-reconstruct`.
- Filtering, boundary handling, label merging, or repair: use `em-segmentation-postprocess`.
- CREMI, VOI, Adapted Rand, synapse, or object metrics: use `em-segmentation-evaluate`.
- CloudVolume, downsampling, mesh, or Neuroglancer: use `em-neuroglancer-publish`.
- Area, volume, density, skeleton, branch, or plots: use `em-morphology-analyze`.
- Voxel/mesh to point cloud and registration: use `em-pointcloud-register`.
- nnUNet or large-model dataset construction: use `em-dataset-prepare`.

## Safety gates

- Require a dry run before a pipeline writes data.
- Refuse in-place conversion by default.
- Never interpolate instance IDs with linear/cubic interpolation.
- Use `uint64` for intermediate instance reconstruction unless a lower bound is proven safe.
- Keep image/probability merging separate from instance-label merging.
- Require a patch manifest for both tiling and merging.
- Check free space against estimated input, temporary, and output sizes.
- Treat empty blocks as valid data unless the contract says otherwise.
- Preserve legacy outputs unless the user explicitly authorizes overwrite.

## References

- Read `references/pipeline-map.md` to select stages and quality gates.
- Read `references/data-formats.md` when creating or interpreting project YAML.
- Read `references/coordinate-conventions.md` before transpose, resampling, tiling, registration, or Neuroglancer publication.
- Read `references/module-catalog.md` before adapting external reconstruction code.
- Read `references/troubleshooting.md` when validation fails or outputs look spatially inconsistent.

## Completion report

Report the chosen workflow, assumptions, configuration path, commands run, validation results, output paths, unresolved risks, and how to resume. A successful command is not sufficient; the expected data contract must also pass.
