# Release maintenance

The source repository contains inference code, synthetic tests, examples, model identities, documentation and required upstream notices. Keep model weights, patient data, private provenance sidecars, credentials and generated environments outside Git history. Model bundles and built Python distributions belong in versioned release assets.

Before a release, verify code ownership, code licensing and the separate redistribution terms for pretrained and project-created weights; see [LICENSING.md](LICENSING.md). Do not infer a license grant from repository access or from the scGPT code notice.

Distribute only PS-ImmunoFormer (`p34m-20261105`); historical Base metadata is retained for provenance, without a Base download. Use the immutable identifiers in [MODEL_MAP.json](../MODEL_MAP.json). Preserve each bundle's seven files and manifest hashes. Do not rename or edit checksummed internal files when changing an archive's display name. Record archive checksums alongside assets. Rebuild Python distributions from the exact released source.

From the repository root in a compatible environment:

```bash
python -m pip install .
python -m unittest discover -s tests -v
ps-immunoformer --version
ps-immunoformer --help
python -m build
python -m twine check dist/*
```

The CI workflow runs synthetic tests and package checks. Only actual successful runs establish remote CI status. Local testing in an existing environment does not verify every supported Python version or GPU configuration. Use a new software version for prediction-changing changes and document model compatibility.

A source release does not provide the original training data or complete manuscript reproduction. Add only finalized citation metadata and issued DOI identifiers; keep model cards explicit about the internal development-validation design.
