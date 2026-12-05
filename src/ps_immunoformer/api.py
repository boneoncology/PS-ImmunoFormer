"""Bounded-memory inference. Input expression and metadata are never overwritten."""
from datetime import datetime, timezone
from pathlib import Path
import json
import math
import time

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
import torch
try:
    from anndata.io import read_elem
except ImportError:
    from anndata.experimental import read_elem

from . import __version__
from .bundle import read_json, save_json, sha256, verify_bundle
from .preprocessing import tokenize_cells
from .runtime import load_model


def matrix_node(handle, matrix):
    if matrix == "X":
        key, var_key = "X", "var"
    elif matrix == "raw":
        key, var_key = "raw/X", "raw/var"
    elif matrix.startswith("layers/") and len(matrix.split("/")) == 2:
        key, var_key = matrix, "var"
    else:
        raise ValueError("matrix must be X, raw, or layers/NAME")
    if key not in handle or var_key not in handle:
        raise ValueError("Requested expression matrix is missing: " + matrix)
    node = handle[key]
    if isinstance(node, h5py.Group):
        encoding = node.attrs.get("encoding-type")
        if encoding not in ("csr_matrix", b"csr_matrix"):
            raise ValueError("Sparse input must be CSR; convert CSC to CSR in a separate file first")
    return node, read_elem(handle[var_key])


def read_rows(node, start, end):
    if isinstance(node, h5py.Dataset):
        return sparse.csr_matrix(np.asarray(node[start:end], dtype=np.float32))
    pointers = np.asarray(node["indptr"][start:end + 1], dtype=np.int64)
    lo, hi = int(pointers[0]), int(pointers[-1])
    return sparse.csr_matrix((np.asarray(node["data"][lo:hi], dtype=np.float32),
                              np.asarray(node["indices"][lo:hi]), pointers - lo),
                             shape=(end - start, int(node.attrs["shape"][1])))


def prepare_expression(matrix, scale):
    matrix = matrix.tocsr(copy=True)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    if not np.isfinite(matrix.data).all() or (matrix.data < 0).any():
        raise ValueError("Expression contains negative or non-finite values")
    if scale == "counts":
        if not np.allclose(matrix.data, np.rint(matrix.data), atol=1e-5, rtol=0):
            raise ValueError("Declared counts contain fractional values; select the correct matrix/scale")
        totals = np.asarray(matrix.sum(axis=1)).ravel()
        factors = np.divide(1e4, totals, out=np.zeros_like(totals), where=totals > 0)
        matrix = matrix.multiply(factors[:, None]).tocsr()
        matrix.data = np.log1p(matrix.data).astype(np.float32)
    elif scale == "log1p_normalized_1e4":
        if matrix.data.size and matrix.data.max() > math.log1p(1e4) + 1e-3:
            raise ValueError("Values exceed the declared log1p(normalize_total=1e4) scale")
        original = matrix.copy()
        original.data = np.expm1(original.data)
        totals = np.asarray(original.sum(axis=1)).ravel()
        positive = totals > 0
        if positive.any() and not np.allclose(totals[positive], 1e4, rtol=.01, atol=1):
            raise ValueError("Declared log-normalized rows do not recover totals of 10000; "
                             "use the full measured gene matrix and the correct expression scale")
    else:
        raise ValueError("Explicit expression_scale must be counts or log1p_normalized_1e4")
    return matrix


def align_genes(var, training_genes, *, gene_column=None, measured_column=None, minimum_coverage=.95):
    names = pd.Index(var.index if gene_column is None else var[gene_column])
    if names.isna().any() or any(not isinstance(x, str) or not x.strip() for x in names):
        raise ValueError("Gene symbols must be nonempty strings")
    if not names.is_unique:
        raise ValueError("Duplicate gene symbols must be resolved explicitly before annotation")
    positions = names.get_indexer(training_genes)
    present = positions >= 0
    if measured_column:
        flags = var[measured_column]
        normalized = flags.astype(str).str.lower()
        if not normalized.isin(["true", "false", "1", "0"]).all():
            raise ValueError("Measured-gene column must contain boolean values")
        measured = normalized.isin(["true", "1"]).to_numpy()
        present[present] = measured[positions[present]]
    coverage = float(present.mean())
    if present.sum() < 1000 or coverage < minimum_coverage:
        raise ValueError(f"Insufficient measured training genes: {present.sum()}/{len(training_genes)} "
                         f"({coverage:.1%}); need >=1000 and >={minimum_coverage:.1%}. "
                         "Use gene symbols and an unfiltered gene matrix. Coverage is an engineering check.")
    return positions[present], list(np.asarray(training_genes)[present]), {
        "training_genes": len(training_genes), "measured_overlap": int(present.sum()),
        "coverage": coverage, "missing_genes": list(np.asarray(training_genes)[~present]),
        "coverage_threshold_is_not_a_validated_performance_guarantee": True,
        "measured_genes_assumed_from_var": measured_column is None,
    }


def summarize_predictions(probabilities, detected, classes, supported, threshold, minimum_detected):
    n = len(probabilities)
    candidate = np.full(n, "", dtype=object)
    annotation = np.full(n, "Uncertain", dtype=object)
    score, margin, entropy = (np.full(n, np.nan) for _ in range(3))
    support = np.zeros(n, dtype=bool)
    reason = np.full(n, "insufficient_detected_genes", dtype=object)
    rows = np.flatnonzero(detected >= minimum_detected)
    if len(rows):
        p = probabilities[rows]
        if not np.isfinite(p).all() or not np.allclose(p.sum(1), 1, atol=1e-5):
            raise ValueError("Invalid inference probabilities")
        labels = np.asarray(classes)[p.argmax(1)]
        candidate[rows] = labels
        score[rows] = p.max(1)
        ordered = np.sort(p, axis=1)
        margin[rows] = ordered[:, -1] - ordered[:, -2]
        entropy[rows] = -(p * np.log(np.maximum(p, 1e-12))).sum(1)
        support[rows] = np.isin(labels, supported)
        for row in rows:
            flags = []
            if score[row] < threshold:
                flags.append("low_uncalibrated_score")
            if not support[row]:
                flags.append("class_without_development_validation_support")
            reason[row] = ";".join(flags)
            if not flags:
                annotation[row] = candidate[row]
    return pd.DataFrame({"psif_candidate": candidate, "psif_annotation": annotation,
        "psif_max_score": score, "psif_score_margin": margin, "psif_entropy": entropy,
        "psif_detected_model_genes": detected, "psif_validation_supported": support,
        "psif_needs_review": reason != "", "psif_review_reason": reason})


def annotate_h5ad(input_path, model_dir, output_dir, *, matrix="X", expression_scale=None,
                  gene_column=None, measured_column=None, device="cpu", batch_size=16,
                  chunk_rows=256, score_threshold=.8, minimum_detected_genes=100,
                  minimum_gene_coverage=.95, amp=True, threads=8, progress=True):
    """Write predictions.csv, probabilities.npy, annotations.h5ad and provenance.

    annotations.h5ad is an OBS-ONLY sidecar; expression is not copied. Scores are
    uncalibrated softmax outputs. Uncertain is a review flag, not OOD detection.
    Input must contain measured human gene symbols, not HVG-only/targeted panels.
    """
    if expression_scale not in ("counts", "log1p_normalized_1e4"):
        raise ValueError("Specify expression_scale explicitly")
    if any(not isinstance(x, int) or isinstance(x, bool) or x < 1
           for x in (batch_size, chunk_rows, minimum_detected_genes, threads)):
        raise ValueError("Batch/chunk/thread sizes and detected-gene threshold must be positive integers")
    if not 0 <= score_threshold <= 1 or not 0 < minimum_gene_coverage <= 1:
        raise ValueError("Invalid probability or coverage threshold")
    input_path, model_dir, output_dir = map(lambda p: Path(p).resolve(), (input_path, model_dir, output_dir))
    if output_dir.exists():
        raise FileExistsError("Use a new output directory; existing results are not overwritten")
    card = verify_bundle(model_dir)
    config, training_genes = read_json(model_dir / "config.json"), read_json(model_dir / "genes.json")
    classes = config["classes"]
    supported = card["supported_classes"]
    torch.set_num_threads(threads)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    chosen_device = torch.device(device)
    if chosen_device.type not in ("cuda", "cpu"):
        raise ValueError("This release supports CPU and CUDA")
    model = load_model(model_dir, device=str(chosen_device))
    precision = "encoder_fp16_head_fp32" if chosen_device.type == "cuda" and amp else "fp32"
    started = time.monotonic()
    with h5py.File(input_path, "r") as handle:
        obs = read_elem(handle["obs"])
        if len(obs) == 0 or not obs.index.is_unique or obs.index.isna().any():
            raise ValueError("Cell barcodes must be unique and nonmissing, with at least one cell")
        if any(not isinstance(x, str) or not x.strip() for x in obs.index):
            raise ValueError("Cell barcodes must be nonempty strings")
        if any(str(c).startswith("psif_") for c in obs.columns):
            raise ValueError("Input already has psif_ columns; preserve or rename previous annotations first")
        node, var = matrix_node(handle, matrix)
        shape = node.shape if isinstance(node, h5py.Dataset) else tuple(node.attrs["shape"])
        if shape != (len(obs), len(var)):
            raise ValueError("Expression and metadata dimensions differ")
        columns, genes, coverage = align_genes(var, training_genes, gene_column=gene_column,
            measured_column=measured_column, minimum_coverage=minimum_gene_coverage)
        output_dir.mkdir(parents=True, exist_ok=False)
        stat = input_path.stat()
        manifest = dict(status="running", package_version=__version__, model=card["model_id"],
            started_at=datetime.now(timezone.utc).isoformat(),
            input=dict(path=str(input_path), size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                       fingerprint="size_and_mtime_only_not_content_hash"),
            model_manifest_sha256=sha256(model_dir / "manifest.json"), classes=classes,
            expression_matrix=matrix, expression_scale=expression_scale, device=str(chosen_device),
            precision=precision, score_threshold=score_threshold, scores_calibrated=False,
            unknown_detection_validated=False, minimum_detected_genes=minimum_detected_genes,
            gene_coverage=coverage, n_cells=len(obs), cells_completed=0,
            output_h5ad_contains_expression=False, external_validation_performed=False)
        save_json(output_dir / "run_manifest.json", manifest)
        probabilities = np.lib.format.open_memmap(output_dir / "probabilities.npy", mode="w+",
            dtype="float32", shape=(len(obs), len(classes)))
        probabilities[:] = np.nan
        frames = []
        try:
            for start in range(0, len(obs), chunk_rows):
                end = min(start + chunk_rows, len(obs))
                x = prepare_expression(read_rows(node, start, end), expression_scale)[:, columns].tocsr()
                detected = np.diff(x.indptr)
                good = np.flatnonzero(detected >= minimum_detected_genes)
                part = np.full((end-start, len(classes)), np.nan, dtype=np.float32)
                if len(good):
                    ids = obs.index[start:end][good].tolist()
                    tokens, values, _, _ = tokenize_cells(x[good], genes, ids, model.vocab, config)
                    with torch.inference_mode():
                        for begin in range(0, len(good), batch_size):
                            finish = min(begin + batch_size, len(good))
                            t = torch.as_tensor(tokens[begin:finish], dtype=torch.long, device=chosen_device)
                            v = torch.as_tensor(values[begin:finish], dtype=torch.float32, device=chosen_device)
                            with torch.autocast(device_type=chosen_device.type,
                                                enabled=bool(chosen_device.type == "cuda" and amp)):
                                logits = model(t, v)
                            part[good[begin:finish]] = logits.float().softmax(1).cpu().numpy()
                probabilities[start:end] = part
                frame = summarize_predictions(part, detected, classes, supported,
                                              score_threshold, minimum_detected_genes)
                frame.index = obs.index[start:end]
                frames.append(frame)
                manifest["cells_completed"] = end
                manifest["elapsed_seconds"] = time.monotonic() - started
                probabilities.flush()
                save_json(output_dir / "run_manifest.json", manifest)
                if progress:
                    print(f"Annotated {end}/{len(obs)} cells ({100*end/len(obs):.1f}%)", flush=True)
            final_stat = input_path.stat()
            if (final_stat.st_size, final_stat.st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
                raise RuntimeError("Input changed during inference")
            predictions = pd.concat(frames)
            predictions.to_csv(output_dir / "predictions.csv", index_label="cell_id")
            sidecar = ad.AnnData(obs=obs.join(predictions))
            sidecar.uns["ps_immunoformer"] = {
                "version": __version__, "classes": np.asarray(classes, dtype=str),
                "model_manifest_sha256": manifest["model_manifest_sha256"],
                "expression_included": False, "scores_calibrated": False,
                "probabilities_file": "probabilities.npy"}
            sidecar.write_h5ad(output_dir / "annotations.h5ad")
            summary = dict(n_cells=len(obs), candidates=predictions.psif_candidate.value_counts().to_dict(),
                annotations=predictions.psif_annotation.value_counts().to_dict(),
                n_needs_review=int(predictions.psif_needs_review.sum()))
            save_json(output_dir / "summary.json", summary)
            manifest.update(status="completed", finished_at=datetime.now(timezone.utc).isoformat(),
                elapsed_seconds=time.monotonic()-started,
                output_sha256={name:sha256(output_dir/name) for name in
                    ("predictions.csv", "annotations.h5ad", "probabilities.npy", "summary.json")})
            save_json(output_dir / "run_manifest.json", manifest)
            return manifest
        except BaseException as error:
            manifest.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                            error=str(error))
            save_json(output_dir / "run_manifest.json", manifest)
            raise
        finally:
            probabilities.flush()
            del probabilities
