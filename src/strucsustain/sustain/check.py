"""check stage — validate that a config's column mapping matches the data.

Runs BEFORE any fitting so a new dataset fails fast with an actionable list of
problems instead of a deep ``KeyError`` halfway through the build. It reads only
the CSV headers (and the single target column for value checks), so it is fast.

What it verifies, all driven by the same config keys the build stage consumes:
  - every ``data.tables`` file exists and carries ``data.id_column``
  - ``cohort_filter`` source + ``require_nonnull`` columns resolve
  - ``labels`` source/target column resolve and the control/disease *values*
    actually occur in the target column (catches a mis-set control_value)
  - every ``features[*]`` source table + its columns/left+right/column resolve
  - every ``normalization.covariates[*]`` source + column resolve
  - ``validation.external_validity`` columns resolve in the labels table
  - ``output.passthrough_columns`` resolve (warn-only; build skips missing ones)

Exit status is non-zero when any ERROR is found so it can gate a pipeline.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .config import Config


class _Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.ok: list[str] = []

    def err(self, m: str) -> None:
        self.errors.append(m)

    def warn(self, m: str) -> None:
        self.warnings.append(m)

    def good(self, m: str) -> None:
        self.ok.append(m)

    @property
    def passed(self) -> bool:
        return not self.errors


def _read_header(path: Path) -> list[str] | None:
    try:
        return list(pd.read_csv(path, nrows=0).columns)
    except Exception:
        return None


def check_config(cfg: Config, write: bool = True) -> _Report:
    """Validate the config<->data column mapping. Returns a _Report."""
    rep = _Report()
    id_col = cfg.get("data.id_column", "subject_id")

    # ---- 1. tables exist + carry the id column; cache their headers ----
    headers: dict[str, list[str]] = {}
    tables = cfg.get("data.tables", {})
    if not tables:
        rep.err("data.tables is empty — at least one source table is required.")
    for key in tables:
        if key.startswith("_"):  # _comment* keys are documentation, not tables
            continue
        p = cfg.table_path(key)
        if not p.exists():
            rep.err(f"table '{key}': file not found -> {p}")
            continue
        cols = _read_header(p)
        if cols is None:
            rep.err(f"table '{key}': could not read CSV header -> {p}")
            continue
        headers[key] = cols
        if id_col not in cols:
            rep.err(f"table '{key}': missing id column '{id_col}'")
        else:
            rep.good(f"table '{key}': {len(cols)} columns, id '{id_col}' present")

    def _cols(source: str) -> list[str] | None:
        if source not in tables:
            rep.err(f"source '{source}' is not declared in data.tables")
            return None
        return headers.get(source)

    def _need(source: str, col: str, ctx: str) -> None:
        cols = _cols(source)
        if cols is None:
            return
        if col not in cols:
            rep.err(f"{ctx}: column '{col}' not in table '{source}'")

    # ---- 2. cohort filter ----
    csrc = cfg.get("cohort_filter.source", None)
    if csrc:
        for c in cfg.get("cohort_filter.require_nonnull", []):
            _need(csrc, c, "cohort_filter.require_nonnull")

    # ---- 3. labels: target column + control/disease values present ----
    lsrc = cfg.get("labels.source", None)
    tgt = cfg.get("labels.target_column", None)
    if lsrc and tgt:
        _need(lsrc, tgt, "labels.target_column")
        lcols = headers.get(lsrc)
        if lcols and tgt in lcols:
            try:
                vals = pd.read_csv(cfg.table_path(lsrc), usecols=[tgt])[tgt]
                vals = pd.to_numeric(vals, errors="coerce").dropna().unique().tolist()
                for role in ("control_value", "disease_value"):
                    v = cfg.get(f"labels.{role}", None)
                    if v is not None and v not in vals:
                        rep.warn(f"labels.{role}={v} does not occur in '{tgt}' "
                                 f"(present values: {sorted(vals)[:12]})")
            except Exception as e:
                rep.warn(f"labels: could not scan target values: {e}")
        for rule in cfg.get("labels.reclassify_to_control", []):
            _need(lsrc, rule.get("column", ""), "labels.reclassify_to_control")

    # ---- 4. features ----
    feat_names: list[str] = []
    for spec in cfg.get("features", []):
        name = spec.get("name", "?")
        feat_names.append(name)
        src = spec.get("source")
        if not src:
            rep.err(f"feature '{name}': missing 'source'")
            continue
        if "columns" in spec:
            cols = spec["columns"]
        elif "left" in spec and "right" in spec:
            cols = [spec["left"], spec["right"]]
        elif "column" in spec:
            cols = [spec["column"]]
        else:
            rep.err(f"feature '{name}': needs one of columns / left+right / column")
            continue
        for c in cols:
            _need(src, c, f"feature '{name}'")
    dupes = {n for n in feat_names if feat_names.count(n) > 1}
    if dupes:
        rep.err(f"duplicate feature names: {sorted(dupes)}")
    if feat_names:
        rep.good(f"features: {len(feat_names)} declared")

    # ---- 5. covariates ----
    for c in cfg.get("normalization.covariates", []):
        _need(c.get("source", ""), c.get("column", ""),
              f"normalization.covariate '{c.get('name','?')}'")

    # ---- 6. external validity ----
    if lsrc:
        for c in cfg.get("validation.external_validity", []):
            _need(lsrc, c, "validation.external_validity")

    # ---- 6b. stratify_by: every CV-fold strata column must exist in the
    # labels table. fit.stratify_folds reads them via usecols=[id]+strat_cols,
    # so a missing one is a ValueError at the CV stage. Nothing derives these
    # columns (incl. target_binary) — they must be supplied in the data.
    if lsrc:
        for c in cfg.get("stratify_by", []):
            _need(lsrc, c, "stratify_by")

    # ---- 7. passthrough (warn-only: build silently skips missing) ----
    if lsrc:
        lcols = headers.get(lsrc, [])
        for c in cfg.get("output.passthrough_columns", []):
            if lcols and c not in lcols:
                rep.warn(f"output.passthrough_columns: '{c}' not in '{lsrc}' "
                         "(will be skipped at build)")

    _emit(cfg, rep)
    if write:
        try:
            od = cfg.output_dir
            od.mkdir(parents=True, exist_ok=True)
            (od / "check_report.json").write_text(json.dumps({
                "passed": rep.passed,
                "errors": rep.errors,
                "warnings": rep.warnings,
                "ok": rep.ok,
            }, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
    return rep


def _emit(cfg: Config, rep: _Report) -> None:
    print(f"\n=== column-mapping check :: config='{cfg.name}' ===", flush=True)
    for m in rep.ok:
        print(f"  [ok]   {m}", flush=True)
    for m in rep.warnings:
        print(f"  [warn] {m}", flush=True)
    for m in rep.errors:
        print(f"  [ERR]  {m}", flush=True)
    if rep.passed:
        print(f"  -> PASS ({len(rep.warnings)} warning(s)); config is wired to the data.\n",
              flush=True)
    else:
        print(f"  -> FAIL: {len(rep.errors)} error(s). Fix the column mapping before running.\n",
              flush=True)
