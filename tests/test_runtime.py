import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import torch

from ps_immunoformer.runtime import P34JClassifier, load_full_state, load_model, unused_state_shapes


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1)
        self.vocab = {"A": 0, "B": 1, "C": 2, "<pad>": 3, "<cls>": 4, "<eoc>": 5}
        self.config = dict(schema="ps_immunoformer.runtime.v1", architecture="p34j_scgpt",
            embsize=8, nheads=2, d_hid=16, nlayers=2, dropout=.2, input_emb_style="continuous",
            pad_token="<pad>", pad_value=-2, sequence_length=8, n_bins=51,
            classes=["A", "B", "C"], coarse_mapping=[0, 0, 1], coarse_classes=["first", "second"])
        self.model = P34JClassifier(self.config, self.vocab)
        self.state = dict(self.model.state_dict())
        self.state.update({name: torch.zeros(shape) for name, shape in unused_state_shapes(self.config).items()})
        self.tokens = torch.tensor([[4, 0, 1, 3, 3, 3, 3, 3], [4, 2, 1, 0, 3, 3, 3, 3]])
        self.values = torch.tensor([[-2., 1., 50., -2., -2., -2., -2., -2.], [-2., 25., 4., 7., -2., -2., -2., -2.]])

    def test_full_checkpoint_roundtrip_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            torch.save(self.state, root / "model.pt")
            config = dict(self.config, checkpoint_sha256=hashlib.sha256((root / "model.pt").read_bytes()).hexdigest())
            (root / "config.json").write_text(json.dumps(config))
            (root / "vocab.json").write_text(json.dumps(self.vocab))
            loaded = load_model(root)
            with torch.inference_mode():
                expected = self.model(self.tokens, self.values)
                got = loaded(self.tokens, self.values)
            torch.testing.assert_close(got, expected, atol=0, rtol=0)
            self.assertFalse(any(p.requires_grad for p in loaded.parameters()))
            (root / "model.pt").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_model(root)

    def test_missing_extra_wrong_shape_and_mapping_rejected(self):
        missing = dict(self.state)
        missing.pop("encoder.value_encoder.linear1.bias")
        with self.assertRaisesRegex(ValueError, "missing"):
            load_full_state(self.model, missing)
        extra = dict(self.state, unexpected=torch.zeros(1))
        with self.assertRaisesRegex(ValueError, "unexpected"):
            load_full_state(self.model, extra)
        wrong = dict(self.state)
        wrong["coarse_head.bias"] = torch.zeros(7)
        with self.assertRaisesRegex(ValueError, "shape"):
            load_full_state(self.model, wrong)
        wrong = dict(self.state)
        wrong["coarse_mapping_tensor"] = torch.tensor([1, 1, 0])
        with self.assertRaisesRegex(ValueError, "mapping"):
            load_full_state(self.model, wrong)

    def test_padding_and_fastpath_state_preserved(self):
        state = torch.backends.mha.get_fastpath_enabled()
        with torch.inference_mode():
            result = self.model(self.tokens, self.values)
        self.assertEqual(result.shape, (2, 3))
        self.assertEqual(torch.backends.mha.get_fastpath_enabled(), state)
        wrong = self.values.clone()
        wrong[:, -1] = 0
        with self.assertRaisesRegex(ValueError, "Padding"):
            self.model(self.tokens, wrong)
        with self.assertRaisesRegex(ValueError, "dimensions"):
            self.model(self.tokens[:, :7], self.values[:, :7])


if __name__ == "__main__":
    unittest.main()
