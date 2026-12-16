"""Model entry point.

    python -m strucsustain.cli --config configs/model.example.json --stage <stage> [--fast]

Stages
    check        check that every column named in the config exists in the tables
    build        assemble features and W-scores -> input_zscored.csv
    cv           cross-validation (CVIC, per-fold sequences)
    cv-parallel  cross-validation with one process per fold
    cvfold       one fold (--fold i); used by cv-parallel
    main         full-data fit -> sequences, subtype and stage of each participant
    validate     cross-fold Kendall tau, correlations with severity measures, positional variance diagrams
    all          check -> build -> cv -> main -> validate

--fast uses the config's sustain.fast.* settings (few start points, short MCMC) for a smoke test.
"""
from __future__ import annotations

import argparse
import sys
import time

from .sustain.check import check_config
from .sustain.config import load_config
from .sustain.data import build_input

STAGES = ["check", "build", "cv", "cv-parallel", "cvfold", "main", "validate", "all"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="strucsustain")
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", default="all", choices=STAGES)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--base-dir", default=None)
    ap.add_argument("--no-schema", action="store_true")
    ap.add_argument("--fold", type=int, default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config, base_dir=args.base_dir, validate_schema=not args.no_schema)
    t0 = time.time()
    print(f"=== strucsustain :: config='{cfg.name}' stage='{args.stage}' fast={args.fast} ===", flush=True)

    if args.stage in ("check", "all"):
        if not check_config(cfg).passed:
            print("=== check FAILED: fix the column mapping before fitting ===", flush=True)
            return 2
        if args.stage == "check":
            return 0
    if args.stage in ("build", "all"):
        build_input(cfg)
    if args.stage in ("cv", "cv-parallel", "cvfold", "main", "all"):
        from .sustain import fit       # imports pySuStaIn
        if args.stage == "cvfold":
            if args.fold is None:
                ap.error("--stage cvfold requires --fold <i>")
            fit.run_cv_fold(cfg, args.fold, fast=args.fast)
        if args.stage == "cv-parallel":
            fit.run_cv_parallel(cfg, args.config, fast=args.fast)
        if args.stage in ("cv", "all"):
            fit.run_cv(cfg, fast=args.fast)
        if args.stage in ("main", "all"):
            fit.run_main(cfg, fast=args.fast)
    if args.stage in ("validate", "all"):
        from .sustain.validate import validate
        validate(cfg, fast=args.fast)
    print(f"=== done in {time.time() - t0:.1f}s -> {cfg.output_dir} ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
