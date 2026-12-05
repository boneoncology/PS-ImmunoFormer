# Model card: PS-ImmunoFormer

The single distributed model is **PS-ImmunoFormer** (`p34m-20261105`). The [model map](../MODEL_MAP.json) records its exact source, portable-state and manifest hashes. Immutable original model-card JSON files under `models/` are retained as historical provenance, including metadata for the developmental starting model; they do not indicate additional downloadable models.

| Property | PS-ImmunoFormer |
| --- | --- |
| Figure label | PSIF |
| Immutable bundle | `p34m-20261105` |
| Historical run label | P34M / M |
| Development role | Selected exposure-balanced fine-tuned model |
| Construction | Selected `pilot / exposure_ce / epoch 1`, initialized from the developmental starting model |
| Internal accuracy / micro-F1 | 0.7244089799 |
| Macro-F1 over 26 supported classes | 0.5305834113 |
| Source-local group macro-F1 | 0.5908095638 |

PS-ImmunoFormer uses a single checkpoint at inference. Its developmental starting model, historically named PS-ImmunoFormer-Base (`p34j-20261025`), was a project-development checkpoint, not an unmodified pretrained foundation model. Base is no longer distributed. The encoder derives from scGPT: 12 Transformer layers, 8 heads, width 512, normalized CLS and a linear 36-output classifier. Legacy architecture identifier `p34j_scgpt` and Python class `P34JClassifier` are compatibility identifiers; the supplied bundle determines which weights run.

## Input contract

Use the 28,408-gene canonical axis, counts normalized to 10,000 then log1p or explicitly declared equivalent input, 51-bin positive-expression quantile binning, deterministic barcode-seeded selection, sequence length 1,200 and CLS/pad values of −2. Class order, genes, vocabulary and hashes are checked together. Coverage checks establish input compatibility, not calibrated transfer accuracy.

## Development evidence

The model-development cohort comprises 419,953 training cells and 83,965 development-validation cells. Validation contains 15 sample keys, 9 source-local grouping units and 6 studies. These groups are not a globally deduplicated patient count. All six validation studies also occur in training. The fixed cohort was repeatedly reused for model development and selection; the table is internal development-validation evidence.

Only 26 of 36 labels have validation reference support. The remaining ten have unmeasured class-level recall/F1; assigning zeros under an all-36-label convention does not create evidence for those classes. Original JSON cards retain the full class vocabulary, support and per-class values. The legacy metric field `patient_macro_f1` refers to the recorded source-local grouping convention.

## Limitations

Existing annotations combine identities, states and tumor-associated source labels. Predictions do not establish malignancy, genotype or pathology. Scores are uncalibrated; review flags do not implement validated unknown-cell rejection. No spatial encoder, immune-state classifier or clinical treatment predictor is present. Upstream pretraining overlap, source measurement differences and gene aliases remain incompletely audited. Independent locked evaluation and label review are needed for stronger generalization claims.

## Implementation QA and provenance

The original portable release checked exact tensor export, class order, genes, configuration and source hashes. PS-ImmunoFormer's release-specific CPU equivalence check used eight existing training cells, with zero standalone logit difference; reordered-gene and chunked CLI probabilities agreed within recorded floating-point tolerances. This was implementation QA, not a new accuracy cohort. Its [historical QA report](releases/p34m-20261105.qa.json) records scope and limitations. The supplied ten synthetic unit tests check input handling and runtime behavior; they do not repeat the original real-cell CPU/CUDA experiments.

The immutable bundle cards and manifests retain original display strings because changing those files would invalidate their recorded hashes. Current display names are attached externally in `MODEL_MAP.json`. No weights have been changed or re-exported for naming.

The upstream code commit is `cebd6fae655b9c585a4807daa3ac31bb764f06b4`; its MIT notice is retained. Project licensing and separate pretrained-weight redistribution terms remain unassigned; see [licensing status](LICENSING.md). The distributed bundle contains weights and metadata, not training-cell matrices.
