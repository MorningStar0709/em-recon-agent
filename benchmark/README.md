# EM-ScienceBench scaffold

`benchmark/` is a metadata-first scaffold for volume electron-microscopy
reconstruction and scientific data generation. It records public dataset
provenance, access URLs, annotation roles, coordinate conventions, license
status, and task contracts. It does not contain dataset files.

## Scope

- Runnable-track specifications for SNEMI3D neuron instances, CREMI synaptic
  clefts, and Lucchi/Lucchi++ mitochondria segmentation and morphology.
- Specification-only backlog entries for AC3/AC4 transfer, CREMI partner
  assignment and graph construction, and MitoEM transfer.
- Explicit `unknown` license states where the original provider has not
  published a standard dataset license.
- No automatic dataset download.

Download and use of every dataset must follow the terms of its original
provider. This repository does not redistribute dataset images or labels.
Assets use `local_status: "not-bundled"` because data files are intentionally
absent; `metadata_verified_on` records when upstream metadata was checked, not
whether a local download exists.

## Installation and no-key quickstart

With Python 3.10+, install the benchmark package from this directory:

```bash
python -m pip install .
em-sciencebench datasets list
```

For development, use `python -m pip install -e .`. Without installing, run it
from the repository root:

```bash
PYTHONPATH=benchmark/src python -m em_sciencebench --help
PYTHONPATH=benchmark/src python -m em_sciencebench datasets list
PYTHONPATH=benchmark/src python -m em_sciencebench datasets plan cremi --asset sample-a-cropped
```

`datasets plan` is read-only: it reports the destination, expected size,
available disk space, license status, and whether the download policy requires
manual confirmation. The `fetch` command writes data and should be used only
after reviewing the plan and the provider's terms.

## Layout

```text
registry/       dataset and task registries
schemas/        JSON Schema contracts
src/            acquisition and inspection CLI
docs/           data cards and design notes
```

Start with `docs/V0.1_PLAN.md` and the cards in `docs/datasets/`. Dataset facts
are marked as verified, provisional, or unknown; missing evidence is never
encoded as a negative claim.
