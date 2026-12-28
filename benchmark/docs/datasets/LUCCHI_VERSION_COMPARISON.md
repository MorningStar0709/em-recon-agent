# Lucchi annotation-version policy

## Shared images

Lucchi original and Lucchi++ use exactly the same train and test raw voxels.
They are one image dataset with two ground-truth annotation versions.

## Benchmark tracks

- `primary`: `annotation_version=lucchi-plus-v1`
- `legacy`: `annotation_version=lucchi-original-v1`

Scores from the two tracks must not be mixed in one ranking. Model inputs must
remain identical; only evaluator ground truth changes.

## Unified logical mapping

```text
dataset family: lucchi
case: train | test
raw: shared EPFL image
annotation role: mitochondria_semantic
annotation version: lucchi-original-v1 | lucchi-plus-v1
```

The adapter must normalize both label encodings to boolean/`uint8 {0,1}` in
memory while retaining original files and provenance unchanged.
