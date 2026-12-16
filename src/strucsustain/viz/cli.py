"""Figure entry point.

    python -m strucsustain.viz.cli --config configs/model.example.json --n-subtypes 3

Writes PNG files into ``<output dir>/figures``. Positional variance diagrams are written by the
``validate`` stage of ``strucsustain.cli`` (they need pySuStaIn's own plotting routine).
"""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from ..posthoc.assignments import load_assignments
from ..sustain.config import load_config
from ..sustain.data import feature_names
from . import figures


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="strucsustain.viz")
    ap.add_argument("--config", required=True)
    ap.add_argument("--n-subtypes", type=int, required=True)
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--no-schema", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, validate_schema=not args.no_schema)
    out = cfg.output_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    viz = cfg.get("viz", {})
    ph = cfg.get("posthoc", {})
    written = []

    df = load_assignments(cfg.output_dir, cfg.dataset_name, args.n_subtypes, cfg.get("data.id_column", "subject_id"))
    gcol = ph.get("group_column", "target_yf")
    n_events = len(feature_names(cfg)) * len(cfg.get("sustain.z_vals"))
    labels = {float(k): v for k, v in viz.get("group_labels", {}).items()}
    fig = figures.stage_by_group(df["ml_stage"], pd.to_numeric(df[gcol], errors="coerce"), labels, n_events)
    fig.savefig(out / f"stage_by_group_NS{args.n_subtypes}.png", dpi=args.dpi)
    written.append("stage_by_group")

    res = cfg.output_dir / "results.json"
    if res.exists():
        r = json.loads(res.read_text(encoding="utf-8"))
        pe = r.get("primary_endpoint", {})
        if pe.get("tau_table"):
            figures.model_order(pe["tau_table"], r.get("cvic", {}), pe.get("threshold")).savefig(
                out / "model_order.png", dpi=args.dpi)
            written.append("model_order")
    p = cfg.output_dir / f"posthoc_NS{args.n_subtypes}.json"
    if p.exists():
        post = json.loads(p.read_text(encoding="utf-8"))
        if post.get("domain_onset_by_subtype"):
            figures.onset_stages(post, viz.get("subtype_names")).savefig(
                out / f"onset_stages_NS{args.n_subtypes}.png", dpi=args.dpi)
            written.append("onset_stages")
    print(f"[viz] {out}: {written}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
