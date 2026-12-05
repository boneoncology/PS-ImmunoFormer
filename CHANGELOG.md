# Changelog

## Submission repository — 2026-12-05

- Restricted current model distribution to PS-ImmunoFormer (`p34m-20261105`); retained earlier metadata solely as historical provenance.

- Shortened the introduction and usage instructions for the unpublished manuscript.
- Removed obsolete manuscript and companion-archive descriptions.
- Preserved runtime, model identities, historical evidence and upstream notices.

## Local documentation staging — 2026-11-08

- Adopted PS-ImmunoFormer (PSIF) and PS-ImmunoFormer-Base (PSIF-Base) display names, with immutable model IDs and hashes in `MODEL_MAP.json`.
- Separated software, model assets and revised research materials; omitted old paper drafts and figures.
- Updated README, citation status, model cards and release guidance; removed the old-paper verification step from the software CI.
- Kept inference code, tests and maintainer export scripts unchanged. No public upload, new weights, new accuracy evidence or license grant is implied.

## 0.1.0a2 — local research preview (2026-11-05)

- Added the checksum-pinned exporter for `p34m-20261105` and retained `p34j-20261025`.
- Recommended the selected exposure-balanced pilot checkpoint for annotation.
- Checked state-only export and portable CPU equivalence on eight existing training cells.

## 0.1.0a1 — local research preview (2026-10-26)

- Prepared standalone inference, input checks, review semantics, synthetic tests and the Base bundle.
- Kept model files and private validation fixtures separate from the software runtime.
