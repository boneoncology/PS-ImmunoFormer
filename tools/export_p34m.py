#!/usr/bin/env python3
"""Export the verified P34M model as a portable, state-only research bundle.

This offline developer command reads the original project and never alters it.
An existing release directory is never overwritten. The public bundle contains
no cell matrices, patient records, optimizer state, or original local paths.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import torch


SOURCE_SHA256 = "568902e5cb2276d167626982a6ba099d8469829f2af6a903d649035375d7629f"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked(path, expected):
    path = Path(path)
    require(isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{64}", expected),
            "Invalid expected SHA256 for " + str(path))
    require(digest(path) == expected, "SHA256 mismatch: " + str(path))
    return path


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def verify_sources(project):
    run = project / "results/P34M_balanced_encoder/20261027"
    status = read_json(run / "run_status.json")
    require(status["status"] == "completed", "P34M is not completed")
    selected_path = checked(run / "selected_model.json", status["artifacts"]["selected_model.json"])
    selected = read_json(selected_path)
    require(selected["selected"] == "P34M_development_candidate" and selected["gate"]["passed"],
            "P34M selection gate did not pass")
    require(selected["sha256"] == SOURCE_SHA256, "This exporter is pinned to the audited P34M checkpoint")
    source = checked(selected["path"], SOURCE_SHA256)
    require(source.is_relative_to(run), "Selected checkpoint is outside the P34M run")
    receipt_path = source.parent / "receipt.json"
    checked(receipt_path, status["artifacts"][str(receipt_path.relative_to(run))])
    receipt = read_json(receipt_path)
    require(receipt["provenance"]["model_checkpoint_sha256"] == SOURCE_SHA256,
            "Validation receipt belongs to another checkpoint")
    metrics_path = checked(source.parent / "metrics.json", receipt["artifacts"]["metrics.json"])
    metrics = read_json(metrics_path)
    require(metrics == selected["metrics"], "Selection and validation metrics differ")
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    state, meta = checkpoint["state_dict"], checkpoint["metadata"]
    # M stores task metadata; its frozen input contract is pinned through the
    # verified J initialization, and the M run configuration records that chain.
    from export_p34j import verify_sources as verify_parent_sources
    parent = verify_parent_sources(project)
    parent_meta, parent_sources = parent[1], parent[-1]
    require(meta["initial_checkpoint_sha256"] == digest(parent_sources["checkpoint"]),
            "M initialization is not the verified J checkpoint")
    configuration_path = checked(run / "run_config.json", status["artifacts"]["run_config.json"])
    configuration = read_json(configuration_path)
    require(configuration["initial_checkpoint_sha256"] == meta["initial_checkpoint_sha256"],
            "M initialization differs from its run configuration")
    require(configuration["inputs"]["bundle_manifest"]["sha256"] == parent_meta["bundle_manifest_sha256"],
            "M and J use different bundle contracts")
    for key in ("classes", "coarse_mapping", "coarse_classes"):
        require(meta[key] == parent_meta[key], "M and J label-axis contract differs: " + key)
    meta = dict(meta, bundle_manifest_sha256=parent_meta["bundle_manifest_sha256"],
                asset_manifest_sha256=parent_meta["asset_manifest_sha256"])
    require(all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items()),
            "Checkpoint must contain a tensor-only state dictionary")
    require(all(torch.isfinite(v).all().item() for v in state.values()), "Nonfinite checkpoint tensor")
    bundle_path = checked(project / "results/P34_existing_annotations/20261011_existing_obs/bundle/bundle_manifest.json",
                          meta["bundle_manifest_sha256"])
    bundle = read_json(bundle_path)
    gene_path = checked(bundle["gene_input_contract"]["path"], bundle["gene_input_contract"]["sha256"])
    gene = read_json(gene_path)
    genes_path = checked(gene["genes"]["path"], gene["genes"]["sha256"])
    genes = read_json(genes_path)
    require(len(genes) == gene["n_genes"] == bundle["n_genes"] and len(set(genes)) == len(genes),
            "Invalid canonical training gene axis")
    assets = project / "models/scgpt_whole_human"
    asset_manifest_path = checked(assets / "asset_manifest.json", meta["asset_manifest_sha256"])
    require(digest(asset_manifest_path) == gene["asset_manifest_sha256"], "Asset provenance differs")
    args_path = checked(assets / "args.json", gene["args_sha256"])
    vocab_path = checked(assets / "vocab.json", gene["vocab_sha256"])
    args, vocab, asset_manifest = read_json(args_path), read_json(vocab_path), read_json(asset_manifest_path)
    for token in ("<pad>", "<cls>", "<eoc>"):
        if token not in vocab:
            vocab[token] = len(vocab)
    require(sorted(vocab.values()) == list(range(len(vocab))), "Vocabulary IDs are not contiguous")
    classes = meta["classes"]
    require(classes == bundle["classes"] == receipt["provenance"]["classes"], "Class order differs")
    require(len(classes) == len(set(classes)) == 36, "Expected 36 distinct output classes")
    require(state["coarse_mapping_tensor"].tolist() == meta["coarse_mapping"], "Coarse mapping differs")
    require(tuple(state["head.weight"].shape) == (len(classes), args["embsize"]), "Fine head shape differs")
    require(tuple(state["encoder.encoder.embedding.weight"].shape) == (len(vocab), args["embsize"]),
            "Vocabulary embedding shape differs")
    layer_ids = {int(k.split(".")[3]) for k in state if k.startswith("encoder.transformer_encoder.layers.")}
    require(layer_ids == set(range(args["nlayers"])), "Transformer layer count differs")
    require(gene["sequence_length"] == args["max_seq_len"] == 1200 and gene["n_bins"] == args["n_bins"] == 51,
            "Unexpected sequence length or bin count")
    require(gene["expression_scale"] == "log1p_normalized_1e4" and args["input_emb_style"] == "continuous",
            "Unsupported expression/input embedding protocol")
    vendor = project / "vendor/scgpt_core"
    upstream = read_json(vendor / "upstream_manifest.json")
    for entry in upstream["files"]:
        checked(vendor / entry["file"], entry["sha256"])
    source_paths = {"M_configuration": configuration_path, "parent_checkpoint": parent_sources["checkpoint"],
                    "parent_selection": parent_sources["selection"], "checkpoint": source, "selection": selected_path, "validation_receipt": receipt_path,
                    "validation_metrics": metrics_path, "bundle_manifest": bundle_path,
                    "gene_contract": gene_path, "genes": genes_path, "args": args_path,
                    "vocab": vocab_path, "asset_manifest": asset_manifest_path,
                    "upstream_manifest": vendor / "upstream_manifest.json", "license": vendor / "LICENSE"}
    return state, meta, bundle, gene, genes, args, vocab, selected, upstream, asset_manifest, source_paths


def export(project, output, provenance_path):
    require(not output.exists(), "Refusing to overwrite an existing release: " + str(output))
    require(not provenance_path.exists(), "Refusing to overwrite existing export provenance")
    verified = verify_sources(project)
    state, meta, bundle, gene, genes, args, vocab, selected, upstream, assets, source_paths = verified
    metrics = selected["metrics"]
    classes = meta["classes"]
    supported = [c for c in classes if metrics["by_class"][c]["support"] > 0]
    require(len(supported) == metrics["n_supported_classes"] == 26, "Validation class coverage differs")
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.parent / ("." + output.name + ".export.lock")
    lock_fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        os.close(lock_fd)
        with tempfile.TemporaryDirectory(prefix="." + output.name + ".", dir=output.parent) as staging:
            stage = Path(staging) / "bundle"
            stage.mkdir()
            # Clone each tensor to avoid preserving accidental larger shared storages.
            portable_state = {k: v.detach().cpu().contiguous().clone() for k, v in state.items()}
            with (stage / "model.pt").open("xb") as handle:
                torch.save(portable_state, handle)
                handle.flush()
                os.fsync(handle.fileno())
            model_sha = digest(stage / "model.pt")
            roundtrip = torch.load(stage / "model.pt", map_location="cpu", weights_only=True)
            require(set(roundtrip) == set(state) and all(torch.equal(roundtrip[k], state[k]) for k in state),
                    "State-only export changed model weights")
            config = {key: args[key] for key in ("embsize", "nheads", "d_hid", "nlayers", "n_layers_cls",
                                                "dropout", "input_emb_style", "pad_token", "pad_value", "n_bins")}
            config.update(schema="ps_immunoformer.runtime.v1", architecture="p34j_scgpt",
                          model_file="model.pt", checkpoint_sha256=model_sha, vocab_file="vocab.json",
                          genes_file="genes.json", classes=classes, coarse_mapping=meta["coarse_mapping"],
                          coarse_classes=meta["coarse_classes"], sequence_length=gene["sequence_length"],
                          tokenizer_seed=gene["seed"], min_matched_genes=1000,
                          input_expression_scale=gene["expression_scale"], cls_value=gene["cls_value"])
            summary_keys = ("accuracy", "macro_f1_supported", "macro_f1_all_classes", "patient_macro_f1",
                            "n_cells", "n_classes", "n_supported_classes")
            summary = {key: metrics[key] for key in summary_keys}
            summary.update(micro_f1=metrics["accuracy"], source_local_group_macro_f1=metrics["patient_macro_f1"],
                           n_source_local_groups=len(metrics["by_patient"]), n_patient_groups=len(metrics["by_patient"]),
                           n_studies=len(metrics["by_study"]),
                           metric_scope="Repeated internal development validation; not an independent test")
            upstream_weights = next(item for item in assets["files"] if item["file"] == "best_model.pt")
            card = {
                "schema_version": 1, "model_id": "p34m-20261105", "software_version": "0.1.0a2",
                "display_name": "PS-ImmunoFormer research preview: P34M cell annotation",
                "release_status": "local_research_preview_not_publicly_uploaded",
                "architecture": "scGPT continuous gene/value encoder, 12 Transformer layers, normalized CLS and a 36-label linear classifier",
                "task": "Single-cell RNA-seq annotation agreeing with existing obs annotations",
                "classes": classes, "supported_classes": supported,
                "unsupported_validation_classes": [c for c in classes if c not in supported],
                "validation_support": {c: metrics["by_class"][c]["support"] for c in classes},
                "metrics_summary": summary, "per_class_development_metrics": metrics["by_class"],
                "training_cells": bundle["n_train"], "development_validation_cells": bundle["n_validation"],
                "probabilities_calibrated": False, "ood_detection_validated": False,
                "independent_external_validation": False, "formal_model_acceptance": False,
                "spatial_encoder_present": False, "immune_state_classifier_present": False,
                "malignancy_truth_head_present": False,
                "limitations": [
                    "36 output labels mix cell identities, CAF states, and tumor-associated source labels; only 26 have development-validation support.",
                    "Internal metrics use repeatedly reused development validation, with 9 source-local grouping units and 6 studies; they are not unbiased external performance estimates.",
                    "Existing labels are not an independently adjudicated malignancy, genotype, or pathology truth standard.",
                    "Softmax scores are uncalibrated; an optional score threshold is a review heuristic, not validated unknown-type detection.",
                    "No spatial branch, immune-state prediction, clinical diagnosis, treatment recommendation, or proven Xenium transfer is provided.",
                    "Gene aliases, source measurement universes, and upstream pretraining overlap remain incompletely audited."
                ],
                "intended_use": "Research annotation assistance with marker review and independent evaluation; not clinical decision making.",
                "publication_readiness": "Software research preview with descriptive development evidence; no published software paper, independent external acceptance, or DOI is asserted.",
                "selection": {"parent_model_id": "p34j-20261025", "stage": selected["stage"],
                              "condition": selected["condition"], "epoch": selected["epoch"],
                              "interpretation": "One selected exposure-balanced fine-tuning checkpoint; later continuation checkpoints were not selected."},
                "preprocessing": {"training_expression_scale": gene["expression_scale"], "n_bins": gene["n_bins"],
                                  "sequence_length": gene["sequence_length"], "seed": gene["seed"],
                                  "canonical_gene_count": len(genes), "canonical_gene_order_source_sha256": gene["genes"]["sha256"],
                                  "procedure": "Canonical training gene order; positive-gene quantile binning before deterministic barcode-seeded sampling; CLS/pad value -2."},
                "provenance": {"source_checkpoint_sha256": SOURCE_SHA256, "exported_checkpoint_sha256": model_sha,
                               "selection_sha256": digest(source_paths["selection"]),
                               "selection_stage": selected["stage"], "selection_condition": selected["condition"],
                               "selection_epoch": selected["epoch"], "parent_model_id": "p34j-20261025",
                               "upstream_repository": upstream["repository"], "upstream_code_commit": upstream["commit"],
                               "upstream_weights_source": assets["source_folder"],
                               "upstream_weights_sha256": upstream_weights["sha256"],
                               "upstream_pretraining_overlap": assets["pretraining_overlap_with_project"]},
                "licensing": {"upstream_code_license": "MIT", "upstream_code_license_file": "LICENSE.scGPT.txt",
                              "upstream_weights_redistribution_status": "Not established by the recorded asset manifest; confirm before public redistribution.",
                              "project_weights_license": "Not assigned in this local research preview; no public distribution terms are claimed."}
            }
            for name, value in (("config.json", config), ("vocab.json", vocab), ("genes.json", genes), ("model_card.json", card)):
                write_json(stage / name, value)
            shutil.copyfile(source_paths["license"], stage / "LICENSE.scGPT.txt")
            files = {p.name: digest(p) for p in sorted(stage.iterdir()) if p.is_file()}
            manifest = {"schema_version": 1, "files": files}
            write_json(stage / "manifest.json", manifest)
            require(all(digest(stage / name) == sha for name, sha in files.items()), "Export integrity check failed")
            for path in stage.glob("*.json"):
                content = path.read_text(encoding="utf-8")
                require(str(project) not in content and "SOURCE_PATIENT::" not in content and "by_patient" not in content,
                        "Local path or patient-level metadata leaked into " + path.name)
            require(not output.exists(), "Release target appeared during export; refusing overwrite")
            stage.rename(output)
        provenance_path.parent.mkdir(parents=True, exist_ok=True)
        provenance = {"schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
                      "output": str(output), "sources": {k: {"path": str(v), "sha256": digest(v)} for k, v in source_paths.items()},
                      "manifest_sha256": digest(output / "manifest.json"),
                      "tensor_roundtrip_exact": True, "n_state_tensors": len(state),
                      "no_training_matrices_or_patient_rows_exported": True,
                      "exporter_sha256": digest(Path(__file__))}
        write_json(provenance_path, provenance)
    finally:
        lock.unlink(missing_ok=True)
    return {"output": str(output), "provenance": str(provenance_path), "model_sha256": model_sha,
            "n_classes": len(classes), "n_supported_validation_classes": len(supported),
            "n_genes": len(genes), "tensor_roundtrip_exact": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True, help="Private local QA sidecar outside the release bundle")
    args = parser.parse_args()
    project, output, provenance = [p.resolve() for p in (args.project, args.output, args.provenance)]
    require(not provenance.is_relative_to(output), "Private provenance must be outside the public bundle")
    print(json.dumps(export(project, output, provenance), indent=2))


if __name__ == "__main__":
    main()
