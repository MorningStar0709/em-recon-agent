# Dataset-preparation capability map

- Pair image and label files by stable case IDs.
- Split by specimen or biological sample before extracting patches.
- Validate that no specimen crosses train, validation, and test splits.
- Record source paths, shapes, dtypes, annotation roles, and checksums.
- Keep dataset-specific naming rules in recipes; share pairing, splitting,
  validation, and provenance logic.
