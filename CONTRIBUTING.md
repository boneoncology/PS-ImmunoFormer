# Contributing

This is an alpha research annotation package. Before contributing code, consult the current [licensing status](docs/LICENSING.md). Project-wide contribution and redistribution terms are not finalized by this preview.

For bug reports, include the software version, Python/PyTorch versions, operating system, CPU/CUDA device, command, and a minimal synthetic example. Do not upload identifiable patient information, real cell matrices, credentials, or private filesystem paths to public issues.

For code changes:

1. Work on a branch and keep changes focused.
2. Run `python -m unittest discover -s tests -v` from the repository root with the package installed or `PYTHONPATH=src`.
3. Add tests for changed input validation, gene ordering, tokenization, checkpoint loading, or annotation behavior.
4. Explain whether the change affects prediction values or reproducibility. Prediction-changing changes require a new version and a new model compatibility/evaluation record.
5. Keep models, training records, and local QA fixtures outside Git. Public figure data should be curated aggregate data with explicit provenance.

The runtime is pinned to a frozen model contract. Do not silently ignore unknown checkpoint keys, reorder class labels, infer expression scale, overwrite user inputs, or promote uncalibrated model scores to accuracy claims. Independent evaluation data must not be reused to tune model parameters or review thresholds.

Maintainer scripts in `tools/` may read a separate original research project. They do not make that original dataset or training pipeline part of the distributed package.
