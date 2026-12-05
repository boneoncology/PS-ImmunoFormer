"""Integrity checks for local, explicitly supplied model bundles."""
import hashlib
import json
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(part)
    return result.hexdigest()


def save_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def verify_bundle(path):
    root = Path(path).resolve()
    manifest = read_json(root / "manifest.json")
    files = manifest.get("files", {})
    required = {"model.pt", "config.json", "vocab.json", "genes.json", "model_card.json"}
    if manifest.get("schema_version") != 1 or not required.issubset(files):
        raise ValueError("Unsupported or incomplete model manifest")
    for name, digest in files.items():
        target = (root / name).resolve()
        if root not in target.parents or not target.is_file() or sha256(target) != digest:
            raise ValueError("Model integrity check failed: " + name)
    config, card = read_json(root / "config.json"), read_json(root / "model_card.json")
    if config["classes"] != card["classes"]:
        raise ValueError("Config and model card class order differ")
    if config.get("checkpoint_sha256") != files["model.pt"]:
        raise ValueError("Model config checkpoint hash differs from manifest")
    return card
