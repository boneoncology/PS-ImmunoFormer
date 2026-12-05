# PS-ImmunoFormer

PS-ImmunoFormer is research software for assisted annotation of human pan-sarcoma single-cell RNA sequencing data. It reads an `.h5ad` expression file and writes candidate cell labels, prediction scores, review flags and run records. The manuscript is unpublished; this repository accompanies the submission.

[中文说明](README.zh-CN.md) · [Model cards](docs/MODEL_CARD.md) · [Model identities](MODEL_MAP.json) · [Scope](docs/RESEARCH_SCOPE.md)

## Installation

Use Python 3.9–3.12 with PyTorch 2.3. Python 3.9 and PyTorch 2.3.0 have been checked locally. From the downloaded or cloned source directory:

```bash
python -m pip install .
```

## Model and usage

Model bundles are distributed separately from source code. See the repository's [Releases](https://github.com/boneoncology/PS-ImmunoFormer/releases/tag/v0.1.0a2) for available assets. Extract the complete bundle before use; the software does not download weights automatically.

- **PS-ImmunoFormer** (`p34m-20261105`): selected fine-tuned annotation model.
- **PS-ImmunoFormer-Base** (`p34j-20261025`): developmental starting model and comparator.

For raw counts stored in `layers["counts"]`:

```bash
ps-immunoformer annotate \
  --input query.h5ad \
  --model /path/to/p34m-20261105 \
  --output annotation_results \
  --matrix layers/counts --expression-scale counts \
  --device cpu --batch-size 16
```

The output directory must be new. Select the actual expression matrix with `--matrix`; normalized input requires `--expression-scale log1p_normalized_1e4`. Cell barcodes and gene symbols must be unique. Default coverage checks require at least 95% of the frozen training gene axis. Targeted spatial panels, including Xenium, are not validated inputs.

Outputs include `predictions.csv`, `probabilities.npy`, `annotations.h5ad` (annotations without expression), `summary.json` and `run_manifest.json`. Scores are uncalibrated and review flags support manual assessment. See the [Python example](examples/annotate.py) and [notebook](examples/annotation_tutorial.ipynb).

## Evidence and availability

Evaluation reported in the model cards uses repeatedly reused internal development-validation data, not independent external testing. Predictions do not establish malignancy, diagnosis or treatment response. The package provides annotation inference; it is not a complete manuscript reproduction or training pipeline. No patient data are included.

Project code and weight licenses have not been assigned. The upstream scGPT MIT notice is retained; see [licensing](docs/LICENSING.md), [third-party notices](THIRD_PARTY_NOTICES.md) and [citation](CITATION.md). Run the existing synthetic tests with `python -m unittest discover -s tests -v` after installation.
