"""Command line entry point; importing --help does not load torch."""
import argparse
import json
import sys
from . import __version__


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ps-immunoformer", description="Pan-sarcoma research annotation preview")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect-model", help="Verify hashes and show the model card")
    inspect.add_argument("--model", required=True)
    run = commands.add_parser("annotate", help="Annotate h5ad using an explicit local model")
    run.add_argument("--input", required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--matrix", default="X", help="X, raw, or layers/NAME")
    run.add_argument("--expression-scale", required=True, choices=["counts", "log1p_normalized_1e4"])
    run.add_argument("--gene-column", help="Gene symbol column in var; default is var_names")
    run.add_argument("--measured-column", help="Boolean measured-gene column in var")
    run.add_argument("--device", default="cpu", help="cpu, cuda, cuda:0 or auto")
    run.add_argument("--batch-size", type=int, default=16)
    run.add_argument("--chunk-rows", type=int, default=256)
    run.add_argument("--threads", type=int, default=8)
    run.add_argument("--score-threshold", type=float, default=.8)
    run.add_argument("--minimum-detected-genes", type=int, default=100)
    run.add_argument("--minimum-gene-coverage", type=float, default=.95)
    run.add_argument("--no-amp", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "inspect-model":
            from .bundle import verify_bundle
            print(json.dumps(verify_bundle(args.model), ensure_ascii=False, indent=2))
        else:
            from .api import annotate_h5ad
            result = annotate_h5ad(args.input, args.model, args.output, matrix=args.matrix,
                expression_scale=args.expression_scale, gene_column=args.gene_column,
                measured_column=args.measured_column, device=args.device, batch_size=args.batch_size,
                chunk_rows=args.chunk_rows, threads=args.threads, score_threshold=args.score_threshold,
                minimum_detected_genes=args.minimum_detected_genes,
                minimum_gene_coverage=args.minimum_gene_coverage, amp=not args.no_amp)
            print(json.dumps({"status": result["status"], "cells": result["n_cells"], "output": args.output}))
        return 0
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
