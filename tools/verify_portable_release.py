"""Local developer verification on existing training cells, not performance evaluation.

Reads original notebooks only for the reference comparison. Child CLI processes
use the installed wheel, no project imports. Real-cell fixtures stay in local QA
and must not be included in a public distribution.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import torch

from ps_immunoformer.api import read_elem, read_rows, align_genes, prepare_expression
from ps_immunoformer.bundle import read_json, save_json, sha256, verify_bundle
from ps_immunoformer.preprocessing import tokenize_cells
from ps_immunoformer.runtime import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-selection", type=Path, help="Selected research checkpoint JSON; default is legacy J")
    parser.add_argument("--devices", nargs="+", choices=["cpu", "cuda"], default=["cpu"], help="Explicit devices to verify; default CPU")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(8)
    verify_bundle(args.model)
    config = read_json(args.model / "config.json")
    genes = read_json(args.model / "genes.json")
    cohort = args.project / "results/P34_existing_annotations/20261011_existing_obs"
    cells = pd.read_csv(cohort / "bundle/cells.csv.gz", nrows=8, keep_default_na=False)
    assert cells.split.eq("train").all(), "QA may use training cells only"
    gene_protocol = read_json(cohort / "cohort/gene_input_contract.json")
    with h5py.File(gene_protocol["h5ad"]["path"], "r") as handle:
        var = read_elem(handle["raw/var"])
        rows = cells.h5ad_row.to_numpy()
        x = read_rows(handle["raw/X"], int(rows.min()), int(rows.max())+1)[rows-rows.min()]
    query = ad.AnnData(X=x, obs=pd.DataFrame(index=pd.Index(cells.cell_id, name="cell_id")),
                       var=pd.DataFrame(index=var.index))
    input_path = args.output / "local_training_cells_do_not_redistribute.h5ad"
    query.write_h5ad(input_path)
    input_digest = sha256(input_path)
    permutation = np.arange(query.n_vars)[::-1]
    permuted = args.output / "local_permuted_genes_do_not_redistribute.h5ad"
    query[:, permutation].copy().write_h5ad(permuted)
    columns, ordered_genes, _ = align_genes(query.var, genes)
    model = load_model(args.model, "cpu")
    tokens, values, _, _ = tokenize_cells(prepare_expression(x, "log1p_normalized_1e4")[:, columns],
        ordered_genes, query.obs_names.tolist(), model.vocab, config)
    cached_t = np.load(cohort / "bundle/tokens.npy", mmap_mode="r")[:8]
    cached_v = np.load(cohort / "bundle/values.npy", mmap_mode="r")[:8]
    np.testing.assert_array_equal(tokens, cached_t)
    np.testing.assert_array_equal(values, cached_v)
    sys.path.insert(0, str(args.project / "notebooks"))
    from annotation_pilot import load_scgpt
    from p34i_model import P34IClassifier
    source_selection = args.source_selection or args.project / "results/P34J_model_interpolation/20261025/selected_model.json"
    source = read_json(source_selection)
    card = read_json(args.model / "model_card.json")
    assert card["provenance"]["source_checkpoint_sha256"] == source["sha256"], "Bundle is not the selected model"
    assert set(config["classes"]) == set(source["metrics"]["by_class"]), "Metrics label universe differs"
    assert sha256(source["path"]) == source["sha256"]
    payload = torch.load(source["path"], map_location="cpu", weights_only=True)
    encoder, vocab, original_args, _ = load_scgpt(args.project, torch.device("cpu"))
    reference = P34IClassifier(encoder, vocab["<pad>"], config["classes"], config["coarse_mapping"], mode="full")
    reference.load_state_dict(payload["state_dict"], strict=True)
    reference.requires_grad_(False).eval()
    t, v = torch.tensor(tokens, dtype=torch.long), torch.tensor(values, dtype=torch.float32)
    differences = {}
    assert "cpu" in args.devices, "CPU comparison is required for CLI verification"
    logit_differences = {}
    assert payload["metadata"]["classes"] == config["classes"] == card["classes"]
    for device in args.devices:
        reference.to(device)
        model.to(device)
        with torch.inference_mode(), torch.autocast(device_type=device, enabled=(device == "cuda")):
            expected_logits = reference(t.to(device), v.to(device)).float()
            actual_logits = model(t.to(device), v.to(device)).float()
            expected = expected_logits.softmax(1).cpu().numpy()
            actual = actual_logits.softmax(1).cpu().numpy()
        np.testing.assert_allclose(actual_logits.cpu().numpy(), expected_logits.cpu().numpy(), atol=1e-6, rtol=1e-5)
        assert actual.shape == (8, 36)
        logit_differences[device] = float((actual_logits-expected_logits).abs().max().cpu())
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)
        assert np.array_equal(actual.argmax(1), expected.argmax(1))
        differences[device] = float(np.max(np.abs(actual-expected)))
        if device == "cpu":
            expected_cpu = expected
    # CLI uses the installed package in a subprocess whose cwd is not the source.
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    env_python = sys.executable
    outcomes = []
    for name, path, chunk in [("cli_original", input_path, 3), ("cli_permuted", permuted, 5)]:
        command = [env_python, "-m", "ps_immunoformer", "annotate", "--input", str(path),
            "--model", str(args.model), "--output", str(args.output/name), "--matrix", "X",
            "--expression-scale", "log1p_normalized_1e4", "--device", "cpu", "--batch-size", "4",
            "--chunk-rows", str(chunk)]
        completed = subprocess.run(command, cwd=args.output, env=environment, text=True, capture_output=True)
        if completed.returncode:
            raise RuntimeError(completed.stdout + completed.stderr)
        probabilities = np.load(args.output / name / "probabilities.npy")
        np.testing.assert_allclose(probabilities, expected_cpu, atol=1e-6, rtol=1e-5)
        predictions = pd.read_csv(args.output/name/"predictions.csv", keep_default_na=False)
        assert predictions.cell_id.tolist() == cells.cell_id.tolist()
        sidecar = ad.read_h5ad(args.output/name/"annotations.h5ad")
        assert sidecar.n_obs == 8 and sidecar.n_vars == 0
        run = read_json(args.output/name/"run_manifest.json")
        assert run["status"] == "completed"
        assert run["model"] == card["model_id"]
        assert run["classes"] == config["classes"]
        outcomes.append(dict(name=name, max_probability_difference=float(np.max(np.abs(probabilities-expected_cpu)))))
    assert sha256(input_path) == input_digest
    report = dict(status="passed", purpose="implementation_equivalence_not_new_accuracy_evidence",
        n_existing_training_cells=8, cached_tokens_identical=True, cached_values_identical=True,
        devices_verified=args.devices, model_id=card["model_id"], n_output_logits=36,
        source_checkpoint_sha256=source["sha256"], class_order_exact=True,
        standalone_logit_max_difference=logit_differences,
        standalone_probability_max_difference=differences, cli_results=outcomes,
        gene_reordering_and_chunk_size_invariance=True, input_unchanged=True,
        no_protected_test_labels_used=True, wheel_import_path=__import__("ps_immunoformer").__file__)
    save_json(args.output/"verification_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
