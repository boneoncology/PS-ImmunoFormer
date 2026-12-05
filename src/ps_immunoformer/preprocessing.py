"""Frozen P34 preprocessing: positive-gene quantiles, then barcode-seeded sampling.

Quantile digitization is adapted from scGPT's MIT-licensed preprocessing
(copyright 2022 suber, commit cebd6fae655b9c585a4807daa3ac31bb764f06b4).
Local RandomState gives the same per-cell MT19937 numbers without modifying
the process-global NumPy RNG. Column order must be the released training gene
order; the public H5AD API performs this alignment before calling this module.
"""
import hashlib

import numpy as np
from scipy import sparse


def positive_gene_binning(row, n_bins, cell_seed):
    """Match scGPT positive-row binning, including randomized handling of ties."""
    row = np.asarray(row)
    if row.ndim != 1 or not len(row) or not np.isfinite(row).all() or (row <= 0).any():
        raise ValueError("Binning requires a finite, strictly positive expression row")
    bins = np.quantile(row, np.linspace(0, 1, n_bins - 1))
    left_digits = np.digitize(row, bins)
    right_digits = np.digitize(row, bins, right=True)
    rands = np.random.RandomState(cell_seed).rand(len(row))
    digits = np.ceil(rands * (right_digits - left_digits) + left_digits).astype(np.int64)
    return digits.astype(row.dtype)


def tokenize_cells(x, genes, cell_ids, vocab, config, *, length=None, seed=None):
    """Return tokens, binned values, detected-gene counts, and matched-gene count.

    ``x`` must contain measured nonnegative log1p(normalize_total=1e4)
    expression. This function does not infer or transform the expression scale.
    ``genes`` must already be aligned to the ordered released training axis.
    Sparse matrices and dense arrays are supported without whole-matrix
    densification. Duplicate genes and barcodes are rejected explicitly.
    """
    genes, cell_ids = list(genes), list(cell_ids)
    length = config["sequence_length"] if length is None else length
    seed = config["tokenizer_seed"] if seed is None else seed
    if isinstance(length, bool) or not isinstance(length, int) or length < 2:
        raise ValueError("Sequence length must be an integer >= 2")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("Tokenizer seed must be a nonnegative integer")
    if len(getattr(x, "shape", ())) != 2 or x.shape != (len(cell_ids), len(genes)):
        raise ValueError("Expression dimensions do not match genes and cell IDs")
    if not cell_ids or any(not isinstance(v, str) or not v for v in cell_ids) or len(set(cell_ids)) != len(cell_ids):
        raise ValueError("Cell IDs must be nonempty unique strings")
    if any(not isinstance(g, str) or not g for g in genes) or len(set(genes)) != len(genes):
        raise ValueError("Gene names must be nonempty unique strings")
    special = {"<pad>", "<cls>", "<eoc>"}
    if any(g in special for g in genes):
        raise ValueError("Special token names cannot be expression features")
    matched = np.asarray([i for i, gene in enumerate(genes) if gene in vocab], dtype=np.int64)
    minimum = config.get("min_matched_genes", 1000)
    if len(matched) < minimum:
        raise ValueError("Fewer than %d measured genes match the released vocabulary" % minimum)
    matrix = sparse.csr_matrix(x[:, matched] if sparse.issparse(x) else np.asarray(x)[:, matched], copy=True)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    if not np.isfinite(matrix.data).all() or (matrix.data < 0).any():
        raise ValueError("Expression values must be finite and nonnegative")
    gene_ids = np.asarray([vocab[genes[i]] for i in matched], dtype=np.int64)
    tokens = np.full((len(cell_ids), length), vocab[config["pad_token"]], dtype=np.int32)
    values = np.full(tokens.shape, config["pad_value"], dtype=np.float32)
    tokens[:, 0] = vocab["<cls>"]
    n_detected = np.diff(matrix.indptr)
    for i, cell_id in enumerate(cell_ids):
        lo, hi = matrix.indptr[i:i + 2]
        row, columns = matrix.data[lo:hi], matrix.indices[lo:hi]
        if not len(row):
            raise ValueError("No expressed released vocabulary genes: " + cell_id)
        cell_seed = int(hashlib.sha256((str(seed) + ":" + cell_id).encode()).hexdigest()[:8], 16)
        bins = positive_gene_binning(row, config["n_bins"], cell_seed)
        keep = np.arange(len(row))
        if len(keep) > length - 1:
            keep = np.sort(np.random.default_rng(cell_seed).choice(keep, length - 1, replace=False))
        tokens[i, 1:len(keep) + 1] = gene_ids[columns[keep]]
        values[i, 1:len(keep) + 1] = bins[keep]
    return tokens, values, n_detected, len(matched)
