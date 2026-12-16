"""Standardisation entry point.

    python -m strucsustain.standardize.cli --config configs/standardize.example.json --stage all

Stages
    audit     count the hemisphere declared by each rh.aparc.stats file
    volumes   aseg volumes, brainvol measures and eTIV  -> subcortical.csv
    peel      caudate boundary correction               -> subcortical_peel.csv
    cortical  Desikan-Killiany GrayVol / ThickAvg       -> cortical.csv
    exclude   exclusion rules on the clinical table     -> clinical_analysed.csv, exclusion_log.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from . import caudate_peel, cohort, freesurfer, rh_aparc

STAGES = ["audit", "volumes", "peel", "cortical", "exclude", "all"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="strucsustain.standardize")
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", default="all", choices=STAGES)
    args = ap.parse_args(argv)
    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    base = (cfg_path.parent / cfg.get("base_dir", ".")).resolve()
    rel = lambda p: p if Path(p).is_absolute() else base / p   # noqa: E731
    out = Path(rel(cfg["output_dir"]))
    out.mkdir(parents=True, exist_ok=True)
    run = lambda s: args.stage in (s, "all")                   # noqa: E731

    man = None
    if any(run(s) for s in ("audit", "volumes", "peel", "cortical")):
        man = freesurfer.read_manifest(rel(cfg["manifest"]))
        man["recon_dir"] = [str(rel(p)) for p in man["recon_dir"]]
    if run("audit"):
        counts = rh_aparc.audit(man)
        (out / "rh_aparc_audit.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
        print(f"[audit] hemisphere declared by rh.aparc.stats: {counts}")
    if run("volumes"):
        lo, hi = cfg.get("etiv_range_mm3", [800e3, 2500e3])
        sub = freesurfer.subcortical_table(man, (lo, hi))
        sub.to_csv(out / "subcortical.csv", index=False)
        print(f"[volumes] {len(sub)} subjects, eTIV outliers {int(sub['eTIV_outlier'].sum())}")
    if run("peel"):
        sub = pd.read_csv(out / "subcortical.csv", dtype={"subject_id": str})
        n_pass = int(cfg.get("caudate_peel", {}).get("n_pass", 2))
        peel = caudate_peel.peel_table(man, n_pass)
        caudate_peel.apply_peel(sub, peel).to_csv(out / "subcortical_peel.csv", index=False)
        print(f"[peel] caudate corrected with {n_pass} pass(es) for {len(peel)} subjects")
    if run("cortical"):
        rh = cfg.get("rh_stats_dir")
        cort = freesurfer.cortical_table(man, rel(rh) if rh else None,
                                         require_rh_hemi=not cfg.get("allow_rh_mismatch", False))
        cort.to_csv(out / "cortical.csv", index=False)
        print(f"[cortical] {len(cort)} subjects x {cort.shape[1] - 1} columns")
    if run("exclude"):
        clin = pd.read_csv(rel(cfg["clinical_table"]), dtype={"subject_id": str}, low_memory=False)
        kept, log = cohort.apply_exclusions(clin, cfg.get("exclusions", []))
        kept.to_csv(out / "clinical_analysed.csv", index=False)
        (out / "exclusion_log.json").write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
        print("[exclude] " + " -> ".join(f"{s['n']}" for s in log))
    return 0


if __name__ == "__main__":
    sys.exit(main())
