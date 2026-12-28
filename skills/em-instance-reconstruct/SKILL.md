---
name: em-instance-reconstruct
description: Reconstruct volume EM object instances from membrane probabilities, affinities, semantic labels, centers, or boundary predictions using connected components, watershed, multicut, graph features, and label remapping. Use when selecting or running an instance reconstruction algorithm, tuning thresholds, converting 2D predictions to 3D objects, or validating reconstructed instance IDs.
---

# EM Instance Reconstruct

Identify prediction semantics before choosing an algorithm. Read `references/algorithm-selection.md` and `references/code-map.md`.

1. Validate channel meanings, numeric range, axis order, resolution, and ROI.
2. Use connected components for already separated binary objects.
3. Use watershed for boundary/membrane predictions with a defensible seed policy.
4. Use multicut only when graph features and classifier/edge-cost provenance are available.
5. Record all thresholds, smoothing, minimum size, connectivity, beta, and model paths.
6. Use `uint64` intermediate labels and preserve background/ignore semantics.
7. Check object count, size distribution, border contacts, maximum ID, and representative slices.

Never silently reinterpret affinity channels as membrane probabilities.
