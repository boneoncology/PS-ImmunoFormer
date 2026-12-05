"""Standalone, inference-only implementation of the shared P34J/P34M classifier.

The gene and continuous-value encoders follow scGPT (MIT, copyright 2022
suber). See the distribution's third-party notices. No decoder, auxiliary
coarse head, training script, or original foundation checkpoint is needed at
inference. Loading the full exported state validates those unused tensors
explicitly; unknown or missing tensors are never silently ignored.
"""
import hashlib
import json
from pathlib import Path
import threading

import torch
from torch import nn
from torch.nn import functional as F


_MHA_LOCK = threading.RLock()


def load_vocab(path):
    vocab = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(vocab, dict) or any(
        not isinstance(k, str) or not k or isinstance(v, bool) or not isinstance(v, int)
        for k, v in vocab.items()
    ):
        raise ValueError("Vocabulary must map gene/token names to integer IDs")
    if sorted(vocab.values()) != list(range(len(vocab))):
        raise ValueError("Vocabulary IDs must be unique and contiguous")
    for token in ("<pad>", "<cls>", "<eoc>"):
        if token not in vocab:
            vocab[token] = len(vocab)
    return vocab


def _validate_config(config, vocab):
    if config.get("schema") != "ps_immunoformer.runtime.v1":
        raise ValueError("Unsupported model configuration schema")
    if config.get("architecture") != "p34j_scgpt":
        raise ValueError("Unsupported model architecture")
    if config.get("input_emb_style") != "continuous":
        raise ValueError("This runtime supports the continuous-value encoder only")
    for key in ("embsize", "nheads", "d_hid", "nlayers", "sequence_length", "n_bins"):
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 2:
            raise ValueError("Invalid configuration: " + key)
    if config["embsize"] % config["nheads"]:
        raise ValueError("Embedding dimension must be divisible by number of heads")
    if config.get("n_layers_cls", 3) != 3:
        raise ValueError("Unsupported unused classification-decoder structure")
    if config.get("pad_token") != "<pad>" or config.get("pad_value") != -2:
        raise ValueError("The frozen input convention requires <pad> with value -2")
    if not isinstance(config.get("dropout"), (int, float)) or not 0 <= config["dropout"] < 1:
        raise ValueError("Invalid dropout")
    classes = config.get("classes")
    if not isinstance(classes, list) or len(classes) < 2 or len(set(classes)) != len(classes):
        raise ValueError("Classes must be a nonempty ordered list of unique labels")
    if any(not isinstance(label, str) or not label.strip() for label in classes):
        raise ValueError("Invalid class label")
    mapping = config.get("coarse_mapping")
    if not isinstance(mapping, list) or len(mapping) != len(classes) or any(
        isinstance(value, bool) or not isinstance(value, int) for value in mapping
    ):
        raise ValueError("Invalid fine-to-coarse mapping")
    coarse = config.get("coarse_classes")
    if not isinstance(coarse, list) or len(coarse) < 2 or len(set(coarse)) != len(coarse):
        raise ValueError("Invalid coarse class labels")
    if sorted(set(mapping)) != list(range(len(coarse))):
        raise ValueError("Coarse mapping must match the ordered coarse labels")
    if any(token not in vocab for token in ("<pad>", "<cls>", "<eoc>")):
        raise ValueError("Required special tokens are absent")


class GeneEncoder(nn.Module):
    def __init__(self, n_vocab, d_model, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(n_vocab, d_model, padding_idx=padding_idx)
        self.enc_norm = nn.LayerNorm(d_model)

    def forward(self, tokens):
        return self.enc_norm(self.embedding(tokens))


class ContinuousValueEncoder(nn.Module):
    def __init__(self, d_model, dropout):
        super().__init__()
        self.linear1 = nn.Linear(1, d_model)
        self.linear2 = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, values):
        values = torch.clamp(values.unsqueeze(-1), max=512)
        return self.dropout(self.norm(self.linear2(F.relu(self.linear1(values)))))


class P34JClassifier(nn.Module):
    """Normalized CLS embedding followed by the trained 36-class linear head.

    The coarse output is obtained by summing fine-class probabilities outside
    this module. The original unused auxiliary coarse head is not a predictor.
    """
    def __init__(self, config, vocab):
        super().__init__()
        _validate_config(config, vocab)
        self.config = dict(config)
        self.vocab = dict(vocab)
        self.classes = tuple(config["classes"])
        self.pad_id = vocab[config["pad_token"]]
        dim = config["embsize"]
        self.encoder = nn.Module()
        self.encoder.encoder = GeneEncoder(len(vocab), dim, self.pad_id)
        self.encoder.value_encoder = ContinuousValueEncoder(dim, config["dropout"])
        layer = nn.TransformerEncoderLayer(
            dim, config["nheads"], config["d_hid"], config["dropout"],
            batch_first=True, activation="relu", norm_first=False,
        )
        self.encoder.transformer_encoder = nn.TransformerEncoder(
            layer, config["nlayers"], enable_nested_tensor=False,
        )
        self.encoder.transformer_encoder.use_nested_tensor = False
        self.head = nn.Linear(dim, len(self.classes))
        self.register_buffer("coarse_mapping_tensor", torch.tensor(config["coarse_mapping"], dtype=torch.long))
        self.requires_grad_(False).eval()

    def _validate_inputs(self, tokens, values):
        if tokens.ndim != 2 or tokens.shape != values.shape or tokens.shape[1] != self.config["sequence_length"]:
            raise ValueError("Tokens and values must have matching (cells, sequence_length) dimensions")
        if not len(tokens):
            raise ValueError("An inference batch must contain at least one cell")
        if tokens.dtype != torch.long or not values.is_floating_point():
            raise ValueError("Tokens must be torch.long and values must be floating point")
        if tokens.device != values.device or tokens.device != self.head.weight.device:
            raise ValueError("Model, tokens, and values must use the same device")
        if (tokens < 0).any() or (tokens >= len(self.vocab)).any() or not torch.isfinite(values).all():
            raise ValueError("Invalid token IDs or nonfinite input values")
        if not tokens[:, 0].eq(self.vocab["<cls>"]).all() or not values[:, 0].eq(-2).all():
            raise ValueError("The first token must be CLS with the frozen value -2")
        pad = tokens.eq(self.pad_id)
        if not values[pad].eq(-2).all():
            raise ValueError("Padding tokens must have value -2")
        real = ~pad
        real[:, 0] = False
        binned = values[real]
        if not ((binned >= 1) & (binned < self.config["n_bins"]) & binned.eq(binned.round())).all():
            raise ValueError("Expressed gene values must be integer quantile bins in [1, n_bins-1]")

    def embedding(self, tokens, values):
        self._validate_inputs(tokens, values)
        padding = tokens.eq(self.pad_id)
        hidden = self.encoder.encoder(tokens) + self.encoder.value_encoder(values)
        # P34I disabled the dtype-sensitive MHA fast path. Preserve that exact
        # execution convention, including when CUDA AMP is chosen by callers.
        with _MHA_LOCK:
            previous = torch.backends.mha.get_fastpath_enabled()
            torch.backends.mha.set_fastpath_enabled(False)
            try:
                for layer in self.encoder.transformer_encoder.layers:
                    hidden = layer(hidden, src_key_padding_mask=padding)
            finally:
                torch.backends.mha.set_fastpath_enabled(previous)
        norm = self.encoder.transformer_encoder.norm
        if norm is not None:
            hidden = norm(hidden)
        return F.normalize(hidden[:, 0], dim=1)

    def forward(self, tokens, values):
        embedding = self.embedding(tokens, values)
        with torch.autocast(device_type=embedding.device.type, enabled=False):
            return self.head(embedding.float())


def unused_state_shapes(config):
    """Exact whitelist of original checkpoint tensors unused by fine inference."""
    dim = config["embsize"]
    result = {
        "encoder.decoder.fc.0.weight": (dim, dim), "encoder.decoder.fc.0.bias": (dim,),
        "encoder.decoder.fc.2.weight": (dim, dim), "encoder.decoder.fc.2.bias": (dim,),
        "encoder.decoder.fc.4.weight": (1, dim), "encoder.decoder.fc.4.bias": (1,),
        "encoder.cls_decoder._decoder.0.weight": (dim, dim),
        "encoder.cls_decoder._decoder.0.bias": (dim,),
        "encoder.cls_decoder._decoder.2.weight": (dim,),
        "encoder.cls_decoder._decoder.2.bias": (dim,),
        "encoder.cls_decoder._decoder.3.weight": (dim, dim),
        "encoder.cls_decoder._decoder.3.bias": (dim,),
        "encoder.cls_decoder._decoder.5.weight": (dim,),
        "encoder.cls_decoder._decoder.5.bias": (dim,),
        "encoder.cls_decoder.out_layer.weight": (1, dim),
        "encoder.cls_decoder.out_layer.bias": (1,),
        "coarse_head.weight": (len(config["coarse_classes"]), dim),
        "coarse_head.bias": (len(config["coarse_classes"]),),
    }
    return result


def load_full_state(model, state):
    """Load the full P34J/P34M state with an explicit shape-validated unused set."""
    if not isinstance(state, dict) or any(not isinstance(k, str) for k in state):
        raise ValueError("Checkpoint must contain a tensor state dictionary")
    required = model.state_dict()
    unused = unused_state_shapes(model.config)
    expected = set(required) | set(unused)
    if set(state) != expected:
        raise ValueError("Checkpoint state differs: missing=%s unexpected=%s" % (
            sorted(expected - set(state))[:8], sorted(set(state) - expected)[:8]))
    shapes = {key: tuple(value.shape) for key, value in required.items()}
    shapes.update(unused)
    for key, shape in shapes.items():
        value = state[key]
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
            raise ValueError("Invalid checkpoint tensor shape: " + key)
        expected_dtype = torch.long if key == "coarse_mapping_tensor" else torch.float32
        if value.dtype != expected_dtype or not torch.isfinite(value).all():
            raise ValueError("Invalid checkpoint tensor dtype or values: " + key)
    if not torch.equal(state["coarse_mapping_tensor"].cpu(), model.coarse_mapping_tensor.cpu()):
        raise ValueError("Checkpoint label mapping differs from configuration")
    model.load_state_dict({key: state[key] for key in required}, strict=True)
    return model


def _digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _asset(root, name):
    if not isinstance(name, str) or Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("Model assets must use a plain file name")
    result = (root / name).resolve()
    if result.parent != root:
        raise ValueError("Model asset must remain inside the model bundle")
    return result


def load_model(bundle, device="cpu"):
    """Load a SHA-256-checked exported full checkpoint without project imports."""
    root = Path(bundle).resolve()
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    vocab = load_vocab(_asset(root, config.get("vocab_file", "vocab.json")))
    checkpoint = _asset(root, config.get("model_file", "model.pt"))
    expected = config.get("checkpoint_sha256")
    if not isinstance(expected, str) or len(expected) != 64 or _digest(checkpoint) != expected:
        raise ValueError("Model checkpoint SHA-256 does not match configuration")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = saved.get("state_dict", saved) if isinstance(saved, dict) else saved
    model = P34JClassifier(config, vocab)
    load_full_state(model, state)
    return model.to(torch.device(device)).eval()
