"""Portable example: python examples/annotate.py --help."""
import argparse
from pathlib import Path

from ps_immunoformer import annotate_h5ad


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--matrix", default="layers/counts")
    parser.add_argument("--expression-scale", required=True,
                        choices=["counts", "log1p_normalized_1e4"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    result = annotate_h5ad(args.input, args.model, args.output,
                          matrix=args.matrix, expression_scale=args.expression_scale,
                          device=args.device, batch_size=args.batch_size)
    print(result["status"])


if __name__ == "__main__":
    main()
