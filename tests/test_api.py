import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
from scipy import sparse
from ps_immunoformer.api import align_genes, prepare_expression, read_rows, summarize_predictions
from ps_immunoformer.bundle import save_json, sha256, verify_bundle


class APIValidationTests(unittest.TestCase):
    def test_gene_order_coverage_and_ambiguity(self):
        genes = ["G" + str(i) for i in range(1100)]
        var = pd.DataFrame(index=genes[::-1])
        columns, got, detail = align_genes(var, genes)
        self.assertEqual(got, genes)
        self.assertEqual(list(var.index[columns]), genes)
        self.assertEqual(detail["coverage"], 1)
        with self.assertRaises(ValueError):
            align_genes(var.iloc[:100], genes)
        with self.assertRaises(ValueError):
            align_genes(pd.DataFrame(index=genes + [genes[0]]), genes)
        var["measured"] = False
        with self.assertRaises(ValueError):
            align_genes(var, genes, measured_column="measured")

    def test_expression_scale_and_sparse_read(self):
        x = sparse.csr_matrix([[1., 2., 0.], [0., 0., 0.], [0., 3., 2.]])
        converted = prepare_expression(x, "counts")
        np.testing.assert_allclose(converted.toarray()[0], [np.log1p(1e4/3), np.log1p(2e4/3), 0], rtol=1e-6)
        self.assertEqual(converted[1].nnz, 0)
        with self.assertRaises(ValueError):
            prepare_expression(sparse.csr_matrix([[.5]]), "counts")
        with self.assertRaises(ValueError):
            prepare_expression(sparse.csr_matrix([[-1]]), "log1p_normalized_1e4")
        with self.assertRaises(ValueError):
            prepare_expression(sparse.csr_matrix([[1., 2.]]), "log1p_normalized_1e4")
        np.testing.assert_allclose(prepare_expression(converted, "log1p_normalized_1e4").toarray(), converted.toarray())
        with tempfile.TemporaryDirectory() as directory:
            with h5py.File(Path(directory)/"test.h5", "w") as f:
                group = f.create_group("X")
                group.attrs["shape"] = x.shape
                for name in ("data", "indices", "indptr"):
                    group.create_dataset(name, data=getattr(x, name))
                np.testing.assert_array_equal(read_rows(group, 1, 3).toarray(), x.toarray()[1:])

    def test_review_rules_do_not_confuse_scores_with_unknown_detection(self):
        p = np.array([[.95, .05], [.6, .4], [.05, .95], [np.nan, np.nan]])
        frame = summarize_predictions(p, np.array([200, 200, 200, 0]), ["A", "B"], ["A"], .8, 100)
        self.assertEqual(frame.psif_annotation.tolist(), ["A", "Uncertain", "Uncertain", "Uncertain"])
        self.assertIn("without_development_validation_support", frame.psif_review_reason.iloc[2])
        self.assertTrue(np.isnan(frame.psif_max_score.iloc[3]))

    def test_bundle_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/"model.pt").write_bytes(b"test fixture only")
            model_hash = sha256(root/"model.pt")
            for name, value in [("config.json", {"classes":["A", "B"], "checkpoint_sha256":model_hash}),
                                ("model_card.json", {"classes":["A", "B"]}), ("vocab.json", {}), ("genes.json", [])]:
                save_json(root/name, value)
            save_json(root/"manifest.json", {"schema_version":1, "files":{p.name:sha256(p) for p in root.iterdir()}})
            verify_bundle(root)
            (root/"model.pt").write_bytes(b"altered")
            with self.assertRaises(ValueError):
                verify_bundle(root)


if __name__ == "__main__":
    unittest.main()
