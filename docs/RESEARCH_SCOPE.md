# Research scope

This repository provides the portable PS-ImmunoFormer annotation runtime, input checks, review flags, usage examples, synthetic tests and model documentation. Model bundles are separate release assets; the runtime uses one bundle per run.

The software predicts the frozen 36-label vocabulary. Labels combine cell identities, stromal states and tumor-associated source labels. Predictions do not establish malignancy, genotype, pathology or treatment response. Scores are uncalibrated, and no spatial encoder or trained immune-state head is implemented. Targeted spatial panels, including Xenium, are not validated inputs.

The associated manuscript is unpublished. Its downstream immune analyses, representations, gene embeddings and attention analyses are outside the public annotation API. This source package is not a complete historical training pipeline or a one-command manuscript reproduction workflow. Export and reference-QA scripts in `tools/` require the separate original research project via explicit input paths.

Performance evidence uses repeatedly reused internal development-validation data; see the [model cards](MODEL_CARD.md). Synthetic tests and portable-runtime equivalence checks assess implementation, not external accuracy. Any future independent evaluation or research artifact should document its own data access, input requirements and analysis scope.

No patient cell matrices, per-cell prediction fixtures, manuscript documents or submission materials are included in this repository.
