# Lucchi++ data card — verified

- Dataset ID: `lucchi-plus`
- Official project: <https://casser.io/connectomics/>
- Citation: Casser et al., *Fast Mitochondria Detection for Connectomics*, MIDL 2020, PMLR 121:111–120, <https://proceedings.mlr.press/v121/casser20a.html>
- Image source: original EPFL Lucchi train/test images
- Annotation version: `lucchi-plus-v1`
- Intended role: primary mitochondria semantic-segmentation ground truth

Lucchi++ corrects boundary inconsistencies, missed/incorrect mitochondria and
misclassifications in the original labels through expert re-annotation and
proofreading. It must not overwrite the original labels because both versions
support different comparison protocols.

## Archive provenance and current mirror

The original project site and ZIP URL were unreachable on 2026-12-28: HTTPS
HEAD requests timed out with no HTTP response. The original archive metadata
is retained for provenance:

- Original URL: <https://www.casser.io/files/lucchi_pp.zip>
- Original bytes: `226288747`
- Original MD5: `32836ed26644eae4a40d372f1dc91c81`
- Original SHA-256: `770ce9e98fc6f29c1b1a250c637e6c5125f2b5f1260e5a7687b55a79e2e8844d`
- Historical archive check: ZIP CRC passed for all members

The current reachable mirror is the PyTorch Connectomics official Hugging Face
repository:

- Mirror page: <https://huggingface.co/pytc/tutorial/tree/main/mito_lucchi%2B%2B>
- Direct ZIP: <https://huggingface.co/pytc/tutorial/resolve/main/mito_lucchi%2B%2B/lucchi%2B%2B.zip?download=true>
- Mirror bytes: `221241859`
- Mirror SHA-256: `d6c29c25db29780f068b40edf27918ad4af8a1ce7d699f043ed91c6b012a0637`
- Registry acquisition path: `data/raw/lucchi-plus/lucchi_pp.zip`

The mirror archive is not byte-identical to the original ZIP. The registry uses
the mirror URL, size, and SHA-256 for download and verification, while keeping
the original URL and checksums as provenance. PyTC also documents a
`just download lucchi++` acquisition route in its official tutorial
instructions.

## Internal structure

```text
Lucchi++/Train_In/   165 raw PNG slices
Lucchi++/Train_Out/  165 corrected-label PNG slices
Lucchi++/Test_In/    165 raw PNG slices
Lucchi++/Test_Out/   165 corrected-label PNG slices
```

All slices are `768 × 1024`, and both input stacks exactly match the original
EPFL multipage TIFFs voxel-for-voxel.

Important decoder rule:

- `Train_Out` is single-channel `uint8` with values `{0,255}`.
- `Test_Out` is RGBA. RGB channels are identical; alpha is always 255.
- Test foreground is `R > 0`. Never use alpha as the mask.

## Comparison with original labels

| Split | Changed/all voxels | Original-vs-++ IoU | Original-vs-++ Dice |
|---|---:|---:|---:|
| Train | 1.3861% | 0.8021 | 0.8902 |
| Test | 1.4731% | 0.7812 | ~0.877 |

The differences are large enough to materially affect leaderboard scores.
Every result must record `annotation_version`.

## License

The project describes the data as freely available/free and open research, but
no standard dataset license identifier was found. Keep redistribution status
`unknown` until clarified.

