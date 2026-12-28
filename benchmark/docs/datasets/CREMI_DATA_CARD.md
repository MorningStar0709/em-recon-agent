# CREMI data card — EM-ScienceBench V0.1

## Identity and intended use

- Dataset ID: `cremi`
- Benchmark category: standard supervised benchmark
- Organism: adult *Drosophila melanogaster*
- Imaging: serial-section transmission electron microscopy (ssTEM)
- Intended V0.1 tasks: neuron instance segmentation, synaptic cleft
  detection, partner assignment, and local connectivity construction
- Official source: <https://cremi.org/data/>
- Local root: `data/raw/cremi`

The dataset supports algorithmic evaluation and limited local structure
statistics. It does not support whole-brain or population-level claims.

## Spatial and container conventions

- Container: HDF5
- Logical/source axis order: `zyx`
- Shape of every cropped raw volume: `[125, 1250, 1250]`
- Voxel size: `[40, 4, 4] nm` in `zyx`
- Physical field of view: `[5, 5, 5] µm`

Training volumes contain:

| Logical role | HDF5 path |
|---|---|
| Raw intensity | `volumes/raw` |
| Neuron instances | `volumes/labels/neuron_ids` |
| Synaptic cleft instances | `volumes/labels/clefts` |
| Annotation IDs | `annotations/ids` |
| Annotation locations | `annotations/locations` |
| Annotation types | `annotations/types` |
| Pre/post partner edges | `annotations/presynaptic_site/partners` |

Test `+` volumes contain only `volumes/raw`. Their hidden labels must not be
injected into the agent runtime.

## Recorded assets

| Asset | Split | Bytes | Partner pairs | SHA-256 prefix |
|---|---:|---:|---:|---|
| `sample_A_20160501.hdf` | train | 175,159,177 | 216 | `4c563d1b78ac` |
| `sample_B_20160501.hdf` | train | 167,293,425 | 634 | `887e85521e00` |
| `sample_C_20160501.hdf` | train | 173,102,370 | 1,115 | `2874496f224d` |
| `sample_A+_20160601.hdf` | test | 150,796,127 | hidden | `24078d2afc5d` |
| `sample_B+_20160601.hdf` | test | 151,552,057 | hidden | `39021f9e1e98` |
| `sample_C+_20160601.hdf` | test | 151,769,034 | hidden | `0a37a57f286c` |

Full hashes are stored in `registry/datasets.json` and are the machine source
of truth.

## Split and leakage policy

The official A/B/C files are labelled training volumes; A+/B+/C+ are official
test images. For local development, do not use the `+` volumes for selecting
hyperparameters because public ground truth is unavailable and challenge
evaluation must remain independent.

For V0.1 baseline development:

1. use spatially blocked folds inside A/B/C or leave one whole training volume
   out for validation;
2. never create randomly interleaved neighbouring patches across train and
   validation;
3. record the parent volume and physical bounding box for every patch;
4. reserve official `+` volumes for final inference/submission only;
5. keep evaluation truth outside the EM-ReconAgent tool-access boundary.

## Known limitations and claim boundaries

- Training annotations are curated but not assumed to be error-free.
- The volumes are small local regions and do not represent a whole brain.
- High voxel or cleft accuracy does not imply correct synaptic partnership.
- Cleft labels cannot be treated as independent biological samples voxel by
  voxel.
- Domain transfer conclusions require other specimens, imaging conditions, or
  species; A/B/C alone do not establish broad generalization.
- The official page does not clearly state a reusable dataset license.
  Research use is recorded, but redistribution remains `unknown` until terms
  are confirmed.

## Metadata status

All six cropped assets passed byte-size, SHA-256, HDF5-open, dataset-path,
shape, dtype, and voxel-resolution checks on 2026-07-14. CREMI is included in
the public metadata registry for task specification and baseline development;
the image pixels are not bundled.
