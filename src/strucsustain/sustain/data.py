"""Dataset-agnostic feature assembly + Young-2018 W-score normalization.

The Young 2018 normalization ("W-score"), reproduced exactly:
  1. In the *control* group only, regress the feature on the covariates
     (age, sex, education, ICV/eTIV) by ordinary least squares.
  2. Compute residuals for every subject using the control-fitted coefficients.
  3. Z-score those residuals against the control residual mean/SD.
  4. Sign-flip so that z > 0 always means *atrophy* (disease-ward): flip the
     feature if the disease group's mean residual is below the control's.

All column names, the control definition, the covariates and the feature list
come from the JSON config — nothing here is dataset-specific.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config


# --------------------------------------------------------------------------- #
# table loading + caching
# --------------------------------------------------------------------------- #
def _load_tables(cfg: Config) -> dict[str, pd.DataFrame]:
    tables = {}
    for key in cfg.get("data.tables"):
        if key.startswith("_"):  # _comment* keys are documentation, not tables
            continue
        tables[key] = pd.read_csv(cfg.table_path(key), low_memory=False)
    return tables


def _id_col(cfg: Config) -> str:
    return cfg.get("data.id_column", "subject_id")


def _column(tables: dict[str, pd.DataFrame], source: str, col: str,
            id_col: str, index: pd.Index) -> pd.Series:
    """Pull `col` from table `source`, aligned to `index` of subject ids."""
    df = tables[source]
    if col not in df.columns:
        raise KeyError(f"column '{col}' not found in table '{source}'")
    s = df.set_index(id_col)[col]
    s = s[~s.index.duplicated(keep="first")]
    return s.reindex(index)


# --------------------------------------------------------------------------- #
# cohort + labels
# --------------------------------------------------------------------------- #
def load_cohort(cfg: Config, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Apply cohort filter and build the working label column (target_yf)."""
    id_col = _id_col(cfg)
    src = cfg.get("cohort_filter.source")
    base = tables[src].copy()

    # cohort filter: require_nonnull columns all present
    req = cfg.get("cohort_filter.require_nonnull", [])
    if req:
        ok = base[req].apply(pd.to_numeric, errors="coerce").notna().all(axis=1)
        base = base[ok]
    n_cohort = len(base)

    coh = base[[id_col]].copy()

    # working label: copy target column, then apply reclassification-to-control
    lsrc = cfg.get("labels.source")
    tgt_col = cfg.get("labels.target_column")
    ctrl_val = cfg.get("labels.control_value")
    dis_val = cfg.get("labels.disease_value")
    ltab = tables[lsrc].set_index(id_col)
    ltab = ltab[~ltab.index.duplicated(keep="first")]

    coh = coh.set_index(id_col)
    coh["target_yf"] = pd.to_numeric(ltab[tgt_col].reindex(coh.index), errors="coerce")
    n_reclass = 0
    for rule in cfg.get("labels.reclassify_to_control", []):
        col, eq = rule["column"], rule["equals"]
        vals = pd.to_numeric(ltab[col].reindex(coh.index), errors="coerce")
        mask = vals == eq
        n_reclass += int((mask & (coh["target_yf"] != ctrl_val)).sum())
        coh.loc[mask, "target_yf"] = ctrl_val
    coh = coh.reset_index()

    coh.attrs["n_cohort"] = n_cohort
    coh.attrs["n_reclass_to_control"] = n_reclass
    coh.attrs["control_value"] = ctrl_val
    coh.attrs["disease_value"] = dis_val
    return coh


# --------------------------------------------------------------------------- #
# feature assembly
# --------------------------------------------------------------------------- #
def assemble_features(cfg: Config, tables: dict[str, pd.DataFrame],
                      ids: pd.Index) -> pd.DataFrame:
    """Build the raw (un-normalized) feature matrix from the feature specs."""
    id_col = _id_col(cfg)
    out = pd.DataFrame(index=ids)
    for spec in cfg.get("features"):
        name, source = spec["name"], spec["source"]
        reduce = spec.get("reduce", "mean")
        if "columns" in spec:
            cols = spec["columns"]
        elif "left" in spec and "right" in spec:
            cols = [spec["left"], spec["right"]]
        elif "column" in spec:
            cols = [spec["column"]]
        else:
            raise ValueError(f"feature '{name}' needs columns/left+right/column")
        mat = pd.concat(
            [_column(tables, source, c, id_col, ids) for c in cols], axis=1)
        mat = mat.apply(pd.to_numeric, errors="coerce")
        if reduce == "mean":
            out[name] = mat.mean(axis=1)
        elif reduce == "sum":
            out[name] = mat.sum(axis=1, min_count=len(cols))
        elif reduce == "single":
            out[name] = mat.iloc[:, 0]
        else:
            raise ValueError(f"unknown reduce '{reduce}' for feature '{name}'")
    return out


def feature_names(cfg: Config) -> list[str]:
    return [s["name"] for s in cfg.get("features")]


# --------------------------------------------------------------------------- #
# Young W-score normalization
# --------------------------------------------------------------------------- #
def wscore_normalize(cfg: Config, raw: pd.DataFrame, labels: pd.Series,
                     covariates: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Regress covariates out in controls, z vs control residuals, atrophy-sign."""
    feats = feature_names(cfg)
    ctrl_val = cfg.get("labels.control_value")
    dis_val = cfg.get("labels.disease_value")
    atrophy_positive = cfg.get("normalization.sign_convention",
                               "atrophy_positive") == "atrophy_positive"

    X = covariates.apply(pd.to_numeric, errors="coerce")
    have_cov = X.notna().all(axis=1)
    z = pd.DataFrame(index=raw.index)
    qc = []
    for f in feats:
        y = pd.to_numeric(raw[f], errors="coerce")
        cn_mask = (labels == ctrl_val) & y.notna() & have_cov
        fit_ok = y.notna() & have_cov
        # design matrix [1, covariates]
        Dcn = np.column_stack([np.ones(int(cn_mask.sum())), X[cn_mask].to_numpy(float)])
        beta, *_ = np.linalg.lstsq(Dcn, y[cn_mask].to_numpy(float), rcond=None)
        Dall = np.column_stack([np.ones(int(fit_ok.sum())), X[fit_ok].to_numpy(float)])
        pred = Dall @ beta
        resid = pd.Series(np.nan, index=raw.index)
        resid[fit_ok] = y[fit_ok].to_numpy(float) - pred
        cn_res = resid[cn_mask]
        mu, sd = cn_res.mean(), cn_res.std()
        zf = (resid - mu) / sd
        # atrophy-sign: flip so disease group sits at z > 0
        dis_mask = (labels == dis_val) & resid.notna()
        flip = atrophy_positive and bool(resid[dis_mask].mean() < cn_res.mean())
        if flip:
            zf = -zf
        z[f] = zf
        qc.append({"feature": f, "control_n": int(cn_mask.sum()),
                   "flipped": flip, "control_resid_sd": float(sd)})
    return z, qc


# --------------------------------------------------------------------------- #
# orchestration: build_input
# --------------------------------------------------------------------------- #
def build_input(cfg: Config, write: bool = True) -> pd.DataFrame:
    """Full build stage: cohort -> features -> W-score -> complete-case CSV."""
    id_col = _id_col(cfg)
    tables = _load_tables(cfg)
    coh = load_cohort(cfg, tables)
    ids = pd.Index(coh[id_col].values, name=id_col)

    raw = assemble_features(cfg, tables, ids)

    # covariates (each may come from a different table)
    cov_specs = cfg.get("normalization.covariates")
    cov = pd.DataFrame(index=ids)
    for c in cov_specs:
        cov[c["name"]] = _column(tables, c["source"], c["column"], id_col, ids)

    # align everything on a common RangeIndex (subject order = ids order)
    raw_r = raw.reset_index(drop=True)
    cov_r = cov.reset_index(drop=True)
    labels = pd.Series(coh.set_index(id_col)["target_yf"].reindex(ids).values)
    z, qc = wscore_normalize(cfg, raw_r, labels, cov_r)

    feats = feature_names(cfg)
    z.insert(0, id_col, ids.values)
    z["target_yf"] = labels.values

    # attach passthrough clinical/strat columns from the labels table
    passthrough = cfg.get("output.passthrough_columns", [])
    lsrc = cfg.get("labels.source")
    for col in passthrough:
        if col in tables[lsrc].columns:
            z[col] = _column(tables, lsrc, col, id_col, ids).values

    # complete-case on the features (SuStaIn z-model needs all features present)
    cc = z[feats].notna().all(axis=1)
    z_cc = z[cc].reset_index(drop=True)

    # optionally drop subjects with no working diagnosis label (target_yf is NaN,
    # i.e. neither CN/control nor MCI/AD — the unclassified rows).
    # Default OFF, so every existing config is byte-identical. When ON, the fit is
    # restricted to labelled CN/MCI/AD subjects only; the unlabelled rows never
    # enter the SuStaIn EM/MCMC data matrix. The W-score baseline is provably
    # unchanged because the dropped rows are neither controls (target_yf==ctrl)
    # nor disease (target_yf==dis), so they contribute to neither the control
    # regression nor the disease sign-flip.
    n_unlabelled_dropped = 0
    if cfg.get("labels.drop_unlabeled", False):
        labelled = z_cc["target_yf"].notna()
        n_unlabelled_dropped = int((~labelled).sum())
        z_cc = z_cc[labelled].reset_index(drop=True)

    meta = {
        "config_name": cfg.name,
        "n_cohort_filtered": int(coh.attrs["n_cohort"]),
        "n_reclassified_to_control": int(coh.attrs["n_reclass_to_control"]),
        "n_control": int((labels == coh.attrs["control_value"]).sum()),
        "drop_unlabeled": bool(cfg.get("labels.drop_unlabeled", False)),
        "n_unlabelled_dropped": n_unlabelled_dropped,
        "n_final_completecase": int(len(z_cc)),
        "features": feats, "n_features": len(feats),
        "covariates": [c["name"] for c in cov_specs],
        "qc": qc,
        "target_yf_dist": {str(k): int(v) for k, v in
                           z_cc["target_yf"].value_counts(dropna=False).items()},
    }
    if write:
        out_dir = cfg.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / "input_zscored.csv"
        z_cc.to_csv(csv_path, index=False)
        (out_dir / "input_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[build] {csv_path}  ({len(z_cc)} subjects x {len(feats)} features)")
        if meta["drop_unlabeled"]:
            print(f"[build] drop_unlabeled=ON: removed {n_unlabelled_dropped} "
                  f"unlabelled (target_yf=NaN) subjects from the fit set")
        print(f"[build] control n={meta['n_control']}, reclassified={meta['n_reclassified_to_control']}, "
              f"target dist={meta['target_yf_dist']}")
        # z gradient sanity (should rise control < ... < disease)
        grad = z_cc.groupby("target_yf")[feats].mean().mean(axis=1).round(3).to_dict()
        print(f"[build] mean-z by target (expect ascending): {grad}")
    return z_cc
