# Troubleshooting

| Symptom | Likely cause | Check |
|---|---|---|
| Volume appears rotated/mirrored | Axis permutation or sign mismatch | Stored/array/spatial axis declarations |
| Repeated or missing slices | Lexicographic sorting or index gaps | Natural-sort manifest and slice indices |
| Grid seams in probability map | Wrong overlap/halo merge | Patch manifest and weighting/crop policy |
| Objects split at block borders | Insufficient halo or no instance matching | Boundary contacts and overlap mappings |
| Unrelated objects merge | Threshold too permissive or ID collision | Pair scores, ID offsets, dtype maximum |
| Labels become fractional | Non-nearest interpolation | Resampling order and data kind |
| Labels wrap/disappear | Integer overflow | Pre/post dtype and maximum ID |
| Neuroglancer layers misalign | Resolution/offset/order mismatch | Two-landmark physical-coordinate test |
| Metrics unexpectedly good | Train/validation leakage or ignored ROI | Specimen split, mask and ignore labels |
| Physical measurements implausible | Wrong voxel unit/order | Voxel size, unit conversion and axis order |

When uncertain, reproduce the issue on a small ROI and retain intermediate arrays. Do not diagnose only from a rendered screenshot.
