# Third-party notices

EM-ReconAgent does not bundle or vendor third-party source code, model
checkpoints, datasets, or other binary artifacts. The integrations below are
optional runtime dependencies. Install and use each component under the
license and terms of the exact upstream version you obtain.

| Component | Role in EM-ReconAgent | License / terms | Upstream |
|---|---|---|---|
| nnUNet v2 | NIfTI-based 3D segmentation training and inference | Apache-2.0 | https://github.com/MIC-DKFZ/nnUNet |
| PyTorch Connectomics (PyTC) | HDF5-based segmentation training and inference | MIT | https://github.com/PytorchConnectomics/pytorch_connectomics |
| MedNeXt | MedNeXt-S model architecture used by PyTC configurations | Apache-2.0 | https://github.com/MIC-DKFZ/MedNeXt |
| micro-SAM | Promptable microscopy segmentation and fine-tuning | MIT; underlying SAM/SAM2 models and checkpoints retain their upstream terms | https://github.com/computational-cell-analytics/micro-sam |
| SegNeuron | EM neuron instance segmentation and fine-tuning | MIT for the upstream code and distributed model artifacts | https://github.com/yanchaoz/SegNeuron |
| MitoNet_v1 weights | Mitochondria panoptic segmentation model | CC-BY-4.0 | https://doi.org/10.5281/zenodo.6861565 |
| empanada-dl | MitoNet inference and fine-tuning runtime | Upstream metadata is inconsistent: PyPI 0.1.7 declares BSD-3-Clause, while the repository LICENSE for the same release is GPL-2.0. Follow the license of the exact distribution you install. | https://github.com/volume-em/empanada |

## empanada-dl license inconsistency

The `empanada-dl` 0.1.7 PyPI metadata declares `BSD-3-Clause`, but the repository
`LICENSE` file for the same release is `GPL-2.0`. This repository does not
resolve that upstream inconsistency by re-licensing either code distribution.

- PyPI project page: https://pypi.org/project/empanada-dl/
- PyPI 0.1.7 metadata: https://pypi.org/pypi/empanada-dl/0.1.7/json
- Repository: https://github.com/volume-em/empanada
- Repository license: https://github.com/volume-em/empanada/blob/main/LICENSE

EM-ReconAgent does not include or vendor empanada or any other third-party
source code. It invokes user-installed empanada software only through external
command-line subprocesses.

## MitoNet_v1 model weights

The MitoNet_v1 weights are a separate Zenodo release from the empanada code
license. They are published by R. Conrad and K. Narayan under CC-BY-4.0:

- Version DOI: https://doi.org/10.5281/zenodo.6861565
- Concept DOI: https://doi.org/10.5281/zenodo.6327741
- Zenodo record: https://zenodo.org/records/6861565
- Paper: Conrad and Narayan, *Instance segmentation of mitochondria in electron
  microscopy images with a generalist deep learning model trained on a diverse
  dataset*, Cell Systems 14(1), 58–71 (2023),
  https://doi.org/10.1016/j.cels.2022.12.006

License references checked on 2026-12-28:

- nnUNet: https://github.com/MIC-DKFZ/nnUNet/blob/master/LICENSE
- PyTC: https://github.com/PytorchConnectomics/pytorch_connectomics/blob/master/LICENSE
- MedNeXt: https://github.com/MIC-DKFZ/MedNeXt/blob/main/LICENSE
- micro-SAM: https://github.com/computational-cell-analytics/micro-sam/blob/main/LICENSE
- SegNeuron: https://github.com/yanchaoz/SegNeuron/blob/main/LICENSE
- MitoNet_v1: https://zenodo.org/records/6861565
- empanada-dl metadata: https://pypi.org/pypi/empanada-dl/json
- empanada repository license: https://github.com/volume-em/empanada/blob/main/LICENSE

The Apache License 2.0 in this repository applies to EM-ReconAgent's own source,
tests, configurations, and documentation. It does not relicense optional
third-party tools, model weights, or datasets.
