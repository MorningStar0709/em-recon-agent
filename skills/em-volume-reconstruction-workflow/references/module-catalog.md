# External module catalog

Use this capability map when adapting external reconstruction code. The
catalog is intentionally tool-agnostic: select an implementation only after
reviewing its inputs, outputs, coordinate conventions, and side effects.

| Capability | What to review | Preferred boundary |
|---|---|---|
| Conversion | Dataset keys, dtype, axis order, endianness, overwrite behavior | Pure conversion function plus explicit manifest |
| Tiling and merging | Patch bounds, overlap, halo, missing-block policy | One manifest shared by split and merge |
| Reconstruction | Feature channels, classifier artifacts, graph semantics | Separate I/O, features, model, optimizer, and export |
| Cross-block merging | ID mapping, boundary contacts, dtype capacity | Synthetic regression tests before real data |
| Postprocessing | Removed or changed objects, thresholds, edge policy | Auditable operation log |
| Evaluation | Mask semantics, ignore labels, ROI, units | Task-specific metric adapter |
| Publication | Resolution, offset, axis order, scales, encoding | Validated precomputed or mesh exporter |
| Morphology | Physical units, sample grouping, connected-component limits | Tables first, declarative plots second |
| Registration | Voxel versus physical coordinates, transform direction | Explicit forward/inverse transform contract |
| Dataset preparation | Pairing, specimen-level splits, provenance | Reusable manifest validator |

Before reuse, inspect imports, hard-coded paths, default dimensions, dtype
casts, multiprocessing behavior, and overwrite semantics. Prefer extracting a
small pure function over invoking a whole script.
