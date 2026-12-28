---
name: em-neuroglancer-publish
description: Publish volume EM images and labels as CloudVolume Neuroglancer Precomputed datasets, including metadata creation, chunk upload, multiscale downsampling, segmentation mesh generation, progress tracking, and viewer configuration. Use when creating or validating Neuroglancer layers, diagnosing layer misalignment, or resuming large publication tasks.
---

# EM Neuroglancer Publish

1. Resolve data kind, source shape/order, voxel resolution, offset, layer type, chunk size, and encoding.
2. Validate metadata with `scripts/validate_precomputed_info.py` before uploading.
3. Use image layer settings for intensities and segmentation settings for labels.
4. Upload in resumable chunks and keep durable progress markers.
5. Downsample with data-kind-appropriate methods.
6. Generate mesh only after the base segmentation and scales validate.
7. Verify two physical landmarks across image and label layers.

Read `references/code-map.md`. Never copy legacy dataset paths into a new publication.
