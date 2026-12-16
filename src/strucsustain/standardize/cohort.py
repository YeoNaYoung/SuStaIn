"""Row-level exclusion rules applied to the clinical table before modelling.

Rules are given in the standardisation config, for example

    "exclusions": [
        {"name": "MCI record with global CDR 0", "all": [
            {"column": "diagnosis_code", "equals": 3},
            {"column": "CDR_global", "equals": 0}]}
    ]

A row is removed when every condition of a rule holds. The function returns the kept rows and a
count per rule, so a flow diagram can be drawn without opening the individual-level table.
"""
from __future__ import annotations

import pandas as pd


def _condition(df: pd.DataFrame, cond: dict) -> pd.Series:
    col = pd.to_numeric(df[cond["column"]], errors="coerce") if "equals" in cond and not isinstance(
        cond["equals"], str) else df[cond["column"]]
    if "equals" in cond:
        return col == cond["equals"]
    if "isnull" in cond:
        return df[cond["column"]].isna() if cond["isnull"] else df[cond["column"]].notna()
    raise ValueError(f"unsupported condition: {cond}")


def apply_exclusions(df: pd.DataFrame, rules: list[dict]) -> tuple[pd.DataFrame, list[dict]]:
    kept = df
    log = [{"step": "input", "n": int(len(df)), "removed": 0}]
    for rule in rules:
        mask = pd.Series(True, index=kept.index)
        for cond in rule["all"]:
            mask &= _condition(kept, cond).fillna(False)
        kept = kept[~mask]
        log.append({"step": rule["name"], "n": int(len(kept)), "removed": int(mask.sum())})
    return kept.reset_index(drop=True), log
