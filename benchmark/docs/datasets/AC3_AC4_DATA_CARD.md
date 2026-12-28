# AC3/AC4 data card — metadata card

- Dataset ID: `ac3-ac4`
- Parent dataset: Kasthuri et al. mouse somatosensory cortex
- Data portal: <https://neurodata.io/data/kasthuri15/>
- Download package: <https://software.rc.fas.harvard.edu/lichtman/vast/AC3AC4Package.zip>
- Imaging: serial-section EM
- Voxel size: approximately `[Z,Y,X] = [29,6,6] nm`
- Main labels: human neuron-instance annotations; synapse annotations are also
  reported in the source data services

## Volumes

| Volume | Shape ZYX | Role in published protocol |
|---|---:|---|
| AC3 | `[256,1024,1024]` | bottom 116 train, middle 40 validation, top 100 test |
| AC4 | `[100,1024,1024]` | training |

The exact package members, dtypes, axis order, and label conventions remain
unverified until the archive is inspected.

## Critical relationship to SNEMI3D

AC3/AC4 is a **superset of SNEMI3D**:

- SNEMI3D train is AC4.
- SNEMI3D test is the top 100 slices of AC3.

Therefore AC3/AC4 and SNEMI3D must not be counted as independent datasets in a
cross-domain score. Training on AC3 labels before submitting to the SNEMI3D
test leaderboard would expose the corresponding test region and invalidate the
blind-test interpretation.

Permitted V0.1 uses:

- expanded supervised development;
- reproduction of the published AC3/AC4 split;
- morphology and domain-shift analysis between AC4 and AC3 regions;
- ablation of additional labelled context.

Prohibited claim:

- treating AC4→AC3 or SNEMI3D→AC3 as evidence of independent species,
  specimen, acquisition or project generalization.

## License

The NeuroData Kasthuri2015 portal states that data on the site use ODC-By v1.0.
Redistribution status remains provisional pending confirmation of the terms
distributed with the Harvard VAST package.

## Acquisition placement

Save the original archive unchanged as:

`data/raw/ac3-ac4/AC3AC4Package.zip`

Archive integrity and member filenames should be verified before extraction or
use.

