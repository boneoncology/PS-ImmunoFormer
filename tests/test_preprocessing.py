import unittest

import numpy as np
from scipy import sparse

from ps_immunoformer.preprocessing import positive_gene_binning, tokenize_cells


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.genes = ["G" + str(i) for i in range(1100)]
        self.vocab = {g: i for i, g in enumerate(self.genes)}
        self.vocab.update({"<pad>": 1100, "<cls>": 1101, "<eoc>": 1102})
        self.config = dict(sequence_length=32, tokenizer_seed=2026, n_bins=51,
                           pad_token="<pad>", pad_value=-2, min_matched_genes=1000)

    def test_matches_upstream_tie_digitization_and_preserves_global_rng(self):
        for dtype in (np.float32, np.float64):
            row = np.asarray([1, 1, 1, 1, 2, 4, 9, 9], dtype=dtype)
            seed = 987654
            state = np.random.get_state()
            np.random.seed(seed)
            bins = np.quantile(row, np.linspace(0, 1, 50))
            left, right = np.digitize(row, bins), np.digitize(row, bins, right=True)
            expected = np.ceil(np.random.rand(len(row)) * (right - left) + left).astype(np.int64).astype(dtype)
            np.random.set_state(state)
            got = positive_gene_binning(row, 51, seed)
            after = np.random.get_state()
            self.assertTrue(np.array_equal(got, expected))
            self.assertEqual(got.dtype, dtype)
            self.assertTrue(np.array_equal(state[1], after[1]))
            self.assertEqual(state[2:], after[2:])

    def test_chunk_and_dense_sparse_invariance(self):
        x = np.random.default_rng(8).integers(0, 9, (4, 1100)).astype(np.float32)
        ids = ["sample:cell" + str(i) for i in range(4)]
        whole = tokenize_cells(x, self.genes, ids, self.vocab, self.config)
        sparse_result = tokenize_cells(sparse.csr_matrix(x), self.genes, ids, self.vocab, self.config)
        for a, b in zip(whole, sparse_result):
            np.testing.assert_array_equal(a, b)
        pieces = [tokenize_cells(x[i:i+1], self.genes, ids[i:i+1], self.vocab, self.config) for i in range(4)]
        np.testing.assert_array_equal(whole[0], np.concatenate([p[0] for p in pieces]))
        np.testing.assert_array_equal(whole[1], np.concatenate([p[1] for p in pieces]))
        self.assertTrue((whole[0][:, 0] == self.vocab["<cls>"]).all())
        self.assertTrue((whole[1][:, 0] == -2).all())

    def test_invalid_inputs_are_rejected(self):
        x = np.ones((2, 1100), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "unique"):
            tokenize_cells(x, self.genes, ["same", "same"], self.vocab, self.config)
        duplicate = list(self.genes)
        duplicate[-1] = duplicate[0]
        with self.assertRaisesRegex(ValueError, "unique"):
            tokenize_cells(x, duplicate, ["a", "b"], self.vocab, self.config)
        x[0] = 0
        with self.assertRaisesRegex(ValueError, "No expressed"):
            tokenize_cells(x, self.genes, ["a", "b"], self.vocab, self.config)
        x[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            tokenize_cells(x, self.genes, ["a", "b"], self.vocab, self.config)
        with self.assertRaisesRegex(ValueError, "Fewer"):
            tokenize_cells(x[:, :500], self.genes[:500], ["a", "b"], self.vocab, self.config)


if __name__ == "__main__":
    unittest.main()
