"""Fit stages: stratified cross-validation (CVIC + per-fold sequences) and the
full-data main fit (ML sequence + per-subject subtype/stage assignment).

All hyper-parameters come from the JSON config; ``fast=True`` swaps in the
``sustain.fast`` overrides for an end-to-end smoke test.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .config import Config
from .data import build_input, feature_names, _id_col
from .model import make_sustain
from .subtypes import display_order


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _load_input(cfg: Config) -> pd.DataFrame:
    csv = cfg.output_dir / "input_zscored.csv"
    if not csv.exists():
        _log("input_zscored.csv missing -> running build stage")
        return build_input(cfg)
    return pd.read_csv(csv)


def _mcmc(cfg: Config, key: str, fast: bool) -> int:
    if fast:
        return cfg.get(f"sustain.fast.{key}", 250)
    return cfg.get(f"sustain.{key}")


def _n_folds(cfg: Config, fast: bool) -> int:
    return cfg.get("sustain.fast.n_folds", 3) if fast else cfg.get("sustain.n_folds")


# --------------------------------------------------------------------------- #
def stratify_folds(cfg: Config, subject_ids: pd.Series, n_folds: int,
                   seed: int) -> list[np.ndarray]:
    """StratifiedKFold over the config's stratify_by columns (rare strata pooled)."""
    id_col = _id_col(cfg)
    strat_cols = cfg.get("stratify_by", [])
    if not strat_cols:
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        dummy = np.zeros(len(subject_ids))
        return [test for _, test in skf.split(dummy, dummy)]
    lsrc = cfg.get("labels.source")
    tab = pd.read_csv(cfg.table_path(lsrc), low_memory=False,
                      usecols=[id_col] + strat_cols)
    d = pd.DataFrame({id_col: subject_ids.values}).merge(tab, on=id_col, how="left")
    strat = d[strat_cols[0]].astype(str)
    for c in strat_cols[1:]:
        strat = strat + "|" + d[c].fillna(-1).astype(str)
    counts = strat.value_counts()
    small = counts[counts < n_folds].index
    strat = strat.where(~strat.isin(small), "other")
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return [test for _, test in skf.split(np.zeros(len(d)), strat)]


# --------------------------------------------------------------------------- #
def run_cv(cfg: Config, fast: bool = False) -> dict:
    """Cross-validation fit -> CVIC + per-fold MAP sequence pickles."""
    out = cfg.output_dir
    (out / "pickle_files").mkdir(parents=True, exist_ok=True)
    df = _load_input(cfg)
    feats = feature_names(cfg)
    df = df[df[feats].notna().all(axis=1)].reset_index(drop=True)
    data = df[feats].to_numpy(float)
    seed = cfg.get("sustain.seed", 42)
    n_folds = _n_folds(cfg, fast)
    n_mcmc = _mcmc(cfg, "cv_mcmc", fast)

    _log(f"CV: n={len(df)}, folds={n_folds}, MCMC={n_mcmc:,}, fast={fast}")
    sustain = make_sustain(cfg, data, feats, str(out), cfg.dataset_name,
                           n_mcmc, fast=fast)
    test_idxs = stratify_folds(cfg, df[_id_col(cfg)], n_folds, seed)
    _log(f"fold sizes: {[len(t) for t in test_idxs]}")
    CVIC, loglike = sustain.cross_validate_sustain_model(test_idxs, select_fold=[], plot=False)
    CVIC = np.asarray(CVIC)
    _log(f"CVIC = {CVIC}")
    n_s_max = sustain.N_S_max
    pd.DataFrame({"N_S": list(range(1, n_s_max + 1)),
                  "CVIC": list(CVIC)}).to_csv(out / "cvic.csv", index=False)
    df[[_id_col(cfg)]].to_csv(out / "cv_subject_ids.csv", index=False)
    res = {"n_subjects": int(len(df)), "n_folds": n_folds, "cv_mcmc": n_mcmc,
           "n_s_max": int(n_s_max),
           "CVIC": {f"N_S={i+1}": float(c) for i, c in enumerate(CVIC)}}
    (out / "cv_result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


# --------------------------------------------------------------------------- #
def _cv_setup(cfg: Config, fast: bool):
    """Shared CV setup: load complete-case input, fold partition, MCMC count.

    Deterministic w.r.t. the config (seed-fixed StratifiedKFold), so every
    fold-worker and the aggregation pass reconstruct the *same* test_idxs
    independently — no shared state required.
    """
    out = cfg.output_dir
    (out / "pickle_files").mkdir(parents=True, exist_ok=True)
    df = _load_input(cfg)
    feats = feature_names(cfg)
    df = df[df[feats].notna().all(axis=1)].reset_index(drop=True)
    data = df[feats].to_numpy(float)
    seed = cfg.get("sustain.seed", 42)
    n_folds = _n_folds(cfg, fast)
    n_mcmc = _mcmc(cfg, "cv_mcmc", fast)
    test_idxs = stratify_folds(cfg, df[_id_col(cfg)], n_folds, seed)
    return out, df, feats, data, n_folds, n_mcmc, test_idxs


def run_cv_fold(cfg: Config, fold: int, fast: bool = False) -> None:
    """Compute one CV fold (all subtypes) -> per-fold/subtype pickles.

    Worker entry point for fold-parallel CV. Uses a SerialPool (single process)
    so N concurrent fold-workers occupy N cores cleanly. Loads any pickle that
    already exists (skips its MCMC), writes the rest. Returns nothing — CVIC is
    aggregated later by the ``select_fold=[]`` pass once every fold is on disk.
    """
    out, df, feats, data, n_folds, n_mcmc, test_idxs = _cv_setup(cfg, fast)
    if not (0 <= fold < n_folds):
        raise ValueError(f"fold {fold} out of range 0..{n_folds - 1}")
    _log(f"CV-FOLD {fold}/{n_folds - 1}: n={len(df)}, MCMC={n_mcmc:,}, "
         f"test_n={len(test_idxs[fold])}, serial startpoints")
    sustain = make_sustain(cfg, data, feats, str(out), cfg.dataset_name,
                           n_mcmc, fast=fast, use_parallel=False)
    sustain.cross_validate_sustain_model(test_idxs, select_fold=[fold], plot=False)
    _log(f"CV-FOLD {fold} done -> pickles written")


def run_cv_parallel(cfg: Config, config_path: str, fast: bool = False,
                    n_workers: int | None = None) -> dict:
    """Fold-parallel cross-validation: spawn one worker process per fold, then
    aggregate CVIC from the cached pickles via a single ``select_fold=[]`` pass.

    MCMC is single-threaded and ~99% of CV wall-time, so running the folds
    concurrently (rather than pySuStaIn's sequential fold loop) is the real
    speed lever. Scientifically identical to the sequential fit: each fold is an
    independent CV estimate seeded deterministically (seed-fixed), the CVIC and
    cross-fold tau are computed from the same per-fold pickles either way.
    """
    out, df, feats, data, n_folds, n_mcmc, test_idxs = _cv_setup(cfg, fast)
    if n_workers is None:
        n_workers = n_folds
    log_dir = out / "fold_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    _log(f"CV-PARALLEL: n={len(df)}, folds={n_folds}, MCMC={n_mcmc:,}, "
         f"workers={n_workers}, fold sizes={[len(t) for t in test_idxs]}")

    base_cmd = [sys.executable, "-m", "strucsustain.cli",
                "--config", str(Path(config_path).resolve()), "--stage", "cvfold", "--no-schema"]
    if fast:
        base_cmd.append("--fast")
    env = dict(os.environ)
    # keep BLAS single-threaded per worker so 10 procs don't oversubscribe cores
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[k] = "1"

    running: dict[int, tuple] = {}   # fold -> (Popen, log_handle)
    pending = list(range(n_folds))
    results: dict[int, int] = {}
    repo_root = str(Path(__file__).resolve().parent.parent)

    def _launch(fold: int):
        lf = open(log_dir / f"cv_fold{fold}.log", "w", encoding="utf-8")
        p = subprocess.Popen(base_cmd + ["--fold", str(fold)],
                             cwd=repo_root, env=env, stdout=lf,
                             stderr=subprocess.STDOUT)
        running[fold] = (p, lf)
        _log(f"  launched fold {fold} (pid {p.pid})")

    while pending or running:
        while pending and len(running) < n_workers:
            _launch(pending.pop(0))
        done = []
        for fold, (p, lf) in running.items():
            rc = p.poll()
            if rc is not None:
                lf.close()
                results[fold] = rc
                done.append(fold)
                _log(f"  fold {fold} exited rc={rc} "
                     f"({sum(r == 0 for r in results.values())}/{n_folds} ok)")
        for fold in done:
            running.pop(fold)
        if running:
            time.sleep(5)

    failed = [f for f, rc in results.items() if rc != 0]
    if failed:
        raise RuntimeError(f"fold workers failed: {sorted(failed)} "
                           f"(see {log_dir}/cv_fold<f>.log)")

    _log("all folds complete -> aggregating CVIC from cached pickles")
    return run_cv(cfg, fast=fast)


# --------------------------------------------------------------------------- #
def run_main(cfg: Config, fast: bool = False) -> dict:
    """Full-data fit -> ML sequence + per-subject subtype/stage assignment."""
    out = cfg.output_dir
    out.mkdir(parents=True, exist_ok=True)
    df = _load_input(cfg)
    feats = feature_names(cfg)
    df = df[df[feats].notna().all(axis=1)].reset_index(drop=True)
    data = df[feats].to_numpy(float)
    n_mcmc = _mcmc(cfg, "main_mcmc", fast)
    id_col = _id_col(cfg)

    _log(f"MAIN: n={len(df)}, MCMC={n_mcmc:,}, fast={fast}")
    sustain = make_sustain(cfg, data, feats, str(out), cfg.dataset_name,
                           n_mcmc, fast=fast)
    (samples_sequence, samples_f, ml_subtype, prob_ml_subtype,
     ml_stage, prob_ml_stage, prob_subtype_stage) = sustain.run_sustain_algorithm()

    assign = df[[id_col]].copy()
    for c in cfg.get("stratify_by", []):
        if c in df.columns:
            assign[c] = df[c].values
    assign["ml_subtype"] = ml_subtype.flatten()
    assign["prob_ml_subtype"] = prob_ml_subtype.flatten()
    assign["ml_stage"] = ml_stage.flatten()
    assign["prob_ml_stage"] = prob_ml_stage.flatten()
    assign.to_csv(out / "subject_assignments.csv", index=False)

    # persist the MCMC samples of the top-N_S fit for PVD plotting, plus the full
    # subtype x stage posterior. The argmax labels above hide real ambiguity —
    # so downstream
    # analyses need the posterior, not just the hard call.
    #
    # WARNING: samples_sequence/samples_f come back in *raw* sampler order while
    # ml_subtype above is in *display* order (subtype_and_stage_individuals sorts
    # by descending mean f first). They are stored raw for fidelity, with the
    # permutation alongside; read them through strucsustain.sustain.subtypes.
    # load_display() rather than indexing samples_sequence with an ml_subtype
    # value, which silently transposes subtype labels.
    order = display_order(samples_f)
    np.savez_compressed(out / "main_samples.npz",
                        samples_sequence=samples_sequence, samples_f=samples_f,
                        subtype_order=order,
                        prob_subtype_stage=prob_subtype_stage,
                        subject_id=df[id_col].to_numpy())
    res = {"n_subjects": int(len(df)), "main_mcmc": n_mcmc,
           "n_s_max": int(sustain.N_S_max),
           "subtype_counts": {int(k): int(v) for k, v in
                              assign["ml_subtype"].value_counts().sort_index().items()}}
    (out / "main_result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    _log(f"MAIN done. subtype counts={res['subtype_counts']}")
    return res
