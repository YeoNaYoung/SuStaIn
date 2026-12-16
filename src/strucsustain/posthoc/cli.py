"""Post hoc statistics entry point.

    python -m strucsustain.posthoc.cli --config configs/model.example.json --n-subtypes 3 [--boot 2000]

Reads the fit folder named in the model config and its ``posthoc`` block:

    "posthoc": {
        "group_column": "target_yf",                    # ordered diagnostic group
        "severity_columns": ["MMSE", "CDR_SB"],         # correlated with stage
        "domain_table": "primary",                      # table holding the domain scores
        "domain_columns": {"Memory": "Memory_z", ...},
        "onset": {"bandwidth": 3.0, "impaired_below": -1.5, "min_n_eff": 10, "proportion": 0.5}
    }

Writes ``posthoc_NS<k>.json`` with aggregate values only. No participant-level value is written.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys

import numpy as np
import pandas as pd

from ..sustain.config import load_config
from ..sustain.data import feature_names
from . import stats
from .assignments import load_assignments


def run(cfg, n_subtypes: int, n_boot: int, seed: int = 42) -> dict:
    ph = cfg.get("posthoc", {})
    id_col = cfg.get("data.id_column", "subject_id")
    df = load_assignments(cfg.output_dir, cfg.dataset_name, n_subtypes, id_col)
    n_events = len(feature_names(cfg)) * len(cfg.get("sustain.z_vals"))
    stage = df["ml_stage"].to_numpy(float)
    n = len(df)
    res: dict = {"n": n, "n_subtypes": n_subtypes, "n_boot": n_boot, "seed": seed,
                 "subtype_sizes": {int(k): int(v) for k, v in df["ml_subtype"].value_counts().sort_index().items()}}

    sev = {}
    for col in ph.get("severity_columns", []):
        if col not in df.columns:
            continue
        y = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
        r, m = stats.spearman(stage, y)
        bs = stats.bootstrap(lambda i: stats.spearman(stage[i], y[i])[0], n, n_boot, seed)
        sev[col] = {"rho": r, "n": m, "ci95": stats.percentile_ci(bs)}
    res["stage_severity"] = sev

    gcol = ph.get("group_column", "target_yf")
    if gcol in df.columns:
        g = pd.to_numeric(df[gcol], errors="coerce").to_numpy(float)
        levels = [v for v in np.unique(g[~np.isnan(g)])]
        cl = {}
        for a, b in itertools.combinations(levels, 2):
            d = stats.cliffs_delta(stage[g == a], stage[g == b])
            bs = stats.bootstrap(lambda i: stats.cliffs_delta(stage[i][g[i] == a], stage[i][g[i] == b]),
                                 n, n_boot, seed, strata=np.where(np.isnan(g), -1, g))
            cl[f"{a:g}_vs_{b:g}"] = {"delta": d, "ci95": stats.percentile_ci(bs)}
        res["stage_by_group_cliffs_delta"] = cl

    dom = ph.get("domain_columns", {})
    if dom:
        tab = pd.read_csv(cfg.table_path(ph.get("domain_table", cfg.get("labels.source"))),
                          dtype={id_col: str}, low_memory=False).drop_duplicates(id_col).set_index(id_col)
        o = ph.get("onset", {})
        kw = dict(n_events=n_events, bandwidth=o.get("bandwidth", 3.0), impaired_below=o.get("impaired_below", -1.5),
                  min_n_eff=o.get("min_n_eff", 10.0), onset_proportion=o.get("proportion", 0.5))
        onset = {}
        for s in sorted(res["subtype_sizes"]):
            m = (df["ml_subtype"] == s).to_numpy()
            st = stage[m]
            ids = df.loc[m, id_col]
            per = {}
            for name, col in dom.items():
                z = pd.to_numeric(tab[col].reindex(ids), errors="coerce").to_numpy(float)
                bs = stats.bootstrap(lambda i: stats.onset_stage(st[i], z[i], **kw), len(st), n_boot, seed)
                per[name] = {"onset_stage": stats.onset_stage(st, z, **kw), "ci95": stats.percentile_ci(bs),
                             "rho_stage_score": stats.spearman(st, z)[0]}
            onset[str(int(s))] = per
        res["domain_onset_by_subtype"] = onset
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="strucsustain.posthoc")
    ap.add_argument("--config", required=True)
    ap.add_argument("--n-subtypes", type=int, required=True)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--no-schema", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, validate_schema=not args.no_schema)
    res = run(cfg, args.n_subtypes, args.boot)
    out = cfg.output_dir / f"posthoc_NS{args.n_subtypes}.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[posthoc] {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
