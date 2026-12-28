# EM-ReconAgent

[中文说明 · Chinese](README.zh-CN.md)

[![Code DOI](https://img.shields.io/badge/code%20DOI-10.5281%2Fzenodo.25706686-blue.svg)](https://doi.org/10.5281/zenodo.25706686) [![Report DOI](https://img.shields.io/badge/report%20DOI-10.5281%2Fzenodo.25706803-blue.svg)](https://doi.org/10.5281/zenodo.25706803)

EM-ReconAgent is a LangGraph-based orchestration framework for electron
microscopy (EM) image segmentation and analysis. A unified tool-adapter layer
and CLI wrappers drive heterogeneous segmentation backends, including nnU-Net,
PyTorch Connectomics / MedNeXt, MitoNet, micro-SAM, and SegNeuron. The
repository also includes data-preparation Skills and a public-dataset metadata
scaffold in [`benchmark/`](benchmark/).

## Architecture

The compiled graph follows this main path:

```text
Parser → Router → Planner → DataPrep → EnvManager → Executor → Verifier
                                                                  |
                                                          retry / pass
                                                                  v
                                                             Evaluator
                                                                  |
                                                   auto / human review
                                                                  v
                                                             Presenter
                                                                  v
                                                           MemoryWriter → END
```

Conditional edges also support human-review decisions, fine-tuning through the
trainer, training alerts, and a rule-based planner fallback when no LLM is
configured.

| Path | Responsibility |
|---|---|
| `src/em_recon_agent/graph.py` | LangGraph `StateGraph` construction and conditional routing |
| `src/em_recon_agent/cli.py` | Command-line entry point and result presentation |
| `src/em_recon_agent/nodes/` | Parsing, routing, planning, data preparation, execution, verification, evaluation, training, and review nodes |
| `src/em_recon_agent/tools/` | `ToolAdapter` interface, adapter factory, converters, and backend adapters |
| `src/em_recon_agent/tool_groups/` | YAML-backed tool-group registry and candidate filtering |
| `src/em_recon_agent/memory/` | SQLite-backed run-case memory with optional embeddings |
| `src/em_recon_agent/scripts/` | Conversion, evaluation, monitoring, and backend CLI wrappers |
| `configs/` | Public dataset and backend configuration examples |
| `skills/` | Ten composable EM data-preparation and reconstruction Skills |
| `benchmark/` | Public dataset/task registries, schemas, CLI, and data cards |

## Installation

Python 3.11+ is required. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

For development, use editable mode instead:

```bash
python -m pip install -e .
```

Both modes include the bundled configuration files and wrapper scripts.

`pyproject.toml` is the canonical dependency declaration;
`requirements.txt` simply delegates to it. GPU support is needed only when you
run model training or inference that requires it. Install the PyTorch build
appropriate for your platform and CUDA version.

The external segmentation backends are optional and are not vendored here.
Install only the backends you plan to use, following their upstream instructions:

- nnUNet v2: https://github.com/MIC-DKFZ/nnUNet
- PyTorch Connectomics: https://github.com/PytorchConnectomics/pytorch_connectomics
- MedNeXt: https://github.com/MIC-DKFZ/MedNeXt
- MitoNet / empanada-dl: https://github.com/volume-em/empanada
- MitoNet_v1 weights: https://doi.org/10.5281/zenodo.6861565
- micro-SAM: https://github.com/computational-cell-analytics/micro-sam
- SegNeuron: https://github.com/yanchaoz/SegNeuron

See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for license and upstream
references.

### LLM configuration

Copy the placeholder environment file and set your own OpenAI-compatible API
credentials:

```bash
cp .env.example .env
```

Edit `.env` to set `LLM_API_KEY`, `LLM_BASE_URL`, and `LLM_MODEL`. The framework
also supports the optional `MIMO_*` variables documented in `.env.example`.
`.env` is ignored by Git and must not be committed. Without an API key, the
planner falls back to deterministic rule-based planning; API-backed planning
was not exercised in the no-key smoke tests.

Backend paths can be configured with `PYTC_REPO_PATH`, `NNUNET_DATA_ROOT`,
`SEGNEURON_PATH`, `SAM_PATH`, and `MITONET_PATH`. Conda discovery uses
`CONDA_PATH`, then `CONDA_EXE`, then `conda` on `PATH`, followed by common
per-user and POSIX installation locations.

## No-key quickstart

The following commands were run successfully without an LLM API key or GPU:

```bash
em-recon-agent --help
PYTHONPATH=benchmark/src python -m em_sciencebench --help
PYTHONPATH=benchmark/src python -m em_sciencebench datasets list
PYTHONPATH=benchmark/src python -m em_sciencebench datasets plan cremi --asset sample-a-cropped
PYTHONPATH=benchmark/src python -m em_sciencebench datasets plan lucchi-plus --asset official-archive
python src/em_recon_agent/scripts/_mitonet_finetune_wrapper.py --help
```

`datasets plan` is read-only and reports the planned destination, expected size,
license status, and manual-confirmation policy. It does not download data.

For a real agent run, provide a natural-language query and a data path:

```bash
em-recon-agent "Segment mitochondria" --data-path /path/to/volume --dry-run
```

This command requires the selected backend environment to be available. It was
not part of the no-key smoke test because backend readiness depends on the
user's local installation.

## Public-data pipeline verification

Lucchi++ was originally provided by Casser et al., *Fast Mitochondria Detection
for Connectomics*, MIDL 2020, PMLR 121:111–120
(https://proceedings.mlr.press/v121/casser20a.html). The original project site
https://casser.io/connectomics/ and its ZIP URL were unreachable on 2026-12-28
(HTTPS HEAD requests timed out with no HTTP response). The current reachable
mirror is the PyTorch Connectomics official Hugging Face repository:
https://huggingface.co/pytc/tutorial/tree/main/mito_lucchi%2B%2B, with the direct
archive at
https://huggingface.co/pytc/tutorial/resolve/main/mito_lucchi%2B%2B/lucchi%2B%2B.zip?download=true.
PyTC also documents a `just download lucchi++` acquisition route in its official
tutorial instructions. The mirror archive is a re-packaged copy, so its active
size and SHA-256 differ from the original ZIP; the registry retains the
original URL and checksums as provenance.

The official split contains one training volume and one held-out test volume,
each with shape `(165, 768, 1024)`. The following results are end-to-end
pipeline verification: data conversion, training from scratch, inference, and
independent voxel-level foreground binary evaluation on the held-out test
volume. Dice and IoU were recomputed from the raw predictions and ground truth.

| Backend | Configuration | Dice | IoU | TP | FP | FN |
|---|---|---:|---:|---:|---:|---:|
| nnU-Net v2.8.1 | `PlainConvUNet`, `3d_fullres`, `fold all`, 5 epochs, trained from scratch | 0.9172 | 0.8471 | 8,192,117 | 994,460 | 484,768 |
| PyTorch Connectomics MedNeXt-S | 10 epochs, trained from scratch, `external_weights_path: null` | 0.8842 | 0.7924 | 7,803,246 | 1,170,888 | 873,639 |

These limited-epoch runs verify the correctness of the public-data conversion,
training, and independent evaluation chain; they are not a claim of
state-of-the-art accuracy. The nnU-Net `fold all` in-training validation Dice of
0.9463 is not an independent test metric and is therefore excluded from the
table.

### Pre-trained fine-tuning adaptation (MitoNet)

The official 165-slice training volume was divided contiguously along z into
three training subvolumes (`part0`–`part2`, 135 slices) and one validation
subvolume (`part3`, 30 slices, passed as `--val-ids`). The official 165-slice
test volume remained independent. Fine-tuning used Adam, `lr=1e-4`, 100 epochs,
seed 42, a batch size of one 2D slice, and four randomly sampled slices per
training subvolume per epoch. At the fixed 0.5 threshold, false-negative pixels
fell by 71.6%; 164/165 test slices had higher Dice, with a 95% paired-slice CI
of `[0.142, 0.154]` for the Dice increase.

| Model | Threshold | Test Dice | Test IoU |
|---|---|---:|---:|
| Pre-trained MitoNet_v1 | Default (0.5) | 0.7749 | 0.6326 |
| Pre-trained MitoNet_v1 | Val-calibrated | 0.8571 | 0.7499 |
| Fine-tuned MitoNet_v1 | Default (0.5) | 0.9217 | 0.8547 |
| Fine-tuned MitoNet_v1 | Val-calibrated | 0.9182 | 0.8487 |

Thresholds were selected only on validation `part3` by maximizing volume-level
Dice over 181 candidates from 0.05 to 0.95 in steps of 0.005. The reference run
selected `t*=0.11` Before and `t*=0.605` After. Calibration therefore does not
explain the gain by itself: After at 0.5 exceeds calibrated Before by about
0.0646 Dice, indicating additional domain adaptation beyond threshold movement.
The table records the reference run. Repeated runs with the same seed
reproduce the pre-trained baseline exactly; GPU non-determinism shifts
fine-tuned Dice by at most about 0.0002 (0.9215-0.9217 at threshold 0.5)
and the validation-selected After threshold within 0.605-0.610.

The public protocol and reproduction CLI are included:

```bash
python examples/reproduce_mitonet_lucchi_finetune.py --config configs/mitonet_lucchi_finetune.yaml --lucchi-root /path/to/Lucchi++ --pretrained /path/to/MitoNet_v1.pth --output-dir ./repro_mitonet_ft
```

`--output-dir` may be placed in any working directory. The script writes all
TIFFs, checkpoints, metrics JSON, and logs only beneath that directory and never
writes back to the Lucchi++ source tree or other repository locations. A CUDA
GPU is required because the bundled wrapper has no CPU fallback. The script
uses the existing `torch`, `tifffile`, `numpy`, `pyyaml`, and `pillow`
dependencies.

Lucchi++ must be used under the original provider's terms. The dataset license
is not explicitly identified, so its registry status remains `unknown`. This
repository does not redistribute dataset images or labels.

## Tool-routing check

SegNeuron routing was checked on public SNEMI3D and CREMI samples. Both cases
routed to the SegNeuron adapter (2/2 correct), and the Verifier passed all four
interface checks (4/4). This is a routing and interface check, not a
segmentation-accuracy benchmark.

## Skills

`skills/` contains ten Skills covering dataset preparation, volume conversion,
tiling, instance reconstruction, postprocessing, evaluation, morphology,
point-cloud registration, Neuroglancer publication, and end-to-end workflow
coordination. Each Skill retains its `SKILL.md`, references, and scripts.

The synthetic smoke tests exercise the workflow dry-run and dataset-manifest
validator without touching real data:

```bash
python -m pytest tests/test_public_smoke.py tests/test_mitonet_finetune_split.py tests/test_defaults.py
```

The MitoNet fine-tune wrapper accepts explicit `--train-ids` and `--val-ids`.
When both are supplied, their ID sets must be disjoint. When only `--val-ids`
is supplied, all remaining paired volumes are used for training. For backward
compatibility, supplying only `--train-ids` treats every other pair in the data
directory as validation and emits a warning to keep held-out test volumes in a
separate directory.

## Benchmark scaffold

`benchmark/` provides metadata and task contracts for CREMI, SNEMI3D, Lucchi,
Lucchi++, AC3/AC4, and MitoEM. Dataset licenses marked `unknown` remain unknown;
download and use must follow each original provider's terms. The repository
does not relicense or redistribute dataset files.

Start with [`benchmark/README.md`](benchmark/README.md), then inspect
`benchmark/registry/`, `benchmark/schemas/`, and `benchmark/docs/datasets/`.

## Testing

The public smoke suite is synthetic and no-key. It validates YAML and JSON
parsing, JSON Schema validity, benchmark registry conformance, CLI help,
MitoNet train/validation splitting, conda discovery, and Skills dry-run
behavior:

```bash
python -m pip install pytest pyyaml jsonschema
python -m pytest tests/test_public_smoke.py tests/test_mitonet_finetune_split.py tests/test_defaults.py
```

Tests that require PyTorch, CUDA, external backend packages, or model weights
must be run in an environment where those dependencies are installed.

## License and citation

EM-ReconAgent's own code, tests, configurations, and documentation are released
under the Apache License 2.0. See [`LICENSE`](LICENSE), [`NOTICE`](NOTICE), and
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

If you use this software in research, cite it using
[`CITATION.cff`](CITATION.cff).

A companion technical report, [*EM-ReconAgent: A Tool-Orchestrated Agent Framework for Electron Microscopy Segmentation Workflows*](https://doi.org/10.5281/zenodo.25706803), is available on Zenodo (concept DOI: `10.5281/zenodo.25706802`). Archived software releases are also on Zenodo (concept DOI: `10.5281/zenodo.25706686`; v0.1.0 snapshot: [`10.5281/zenodo.25706687`](https://doi.org/10.5281/zenodo.25706687)).

## Data and code availability

All reported experiments use public datasets obtained from their original
providers.
