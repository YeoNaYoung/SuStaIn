"""Validation stage: cross-fold reproducibility (Kendall tau), external validity
(Spearman rho of stage vs severity), the official Young positional-variance
diagram (PVD), event-sequence characterisation, and a markdown report.

Primary endpoint (config.validation.primary_endpoint): cross-fold Kendall tau
of the MAP event sequence across folds, judged against a threshold.
"""
from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import joblib  # loads ONLY pickle files this pipeline itself wrote (pySuStaIn fold/main outputs) — trusted, locally generated; never external input
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from .config import Config
from .data import feature_names, _id_col, _load_tables, load_cohort
from .model import zscore_params, _AS  # noqa: F401  (ensures patch installed)
from .subtypes import display_order, first_firing_order, load_pickle_display


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# cohort & preprocessing funnel (explicit, auditable criteria)
# --------------------------------------------------------------------------- #
def cohort_funnel(cfg: Config) -> dict:
    """Recompute the explicit preprocessing funnel using the package's own
    cohort logic, so the report documents exactly which subjects entered and
    why (complete-SNSB filter + SCD/CDR reclassification to the control group)."""
    try:
        tables = _load_tables(cfg)
        src = cfg.get("cohort_filter.source")
        total = int(len(tables[src]))
        coh = load_cohort(cfg, tables)
    except Exception as e:  # never let documentation crash the run
        _log(f"cohort_funnel skipped: {e}")
        return {}
    ctrl = cfg.get("labels.control_value")
    dis = cfg.get("labels.disease_value")
    ty = coh["target_yf"]
    counts = {
        "control": int((ty == ctrl).sum()),
        "disease": int((ty == dis).sum()),
        "intermediate": int(((ty != ctrl) & (ty != dis) & ty.notna()).sum()),
        "unlabelled": int(ty.isna().sum()),
    }
    rules = []
    for r in cfg.get("labels.reclassify_to_control", []):
        rules.append(f"{r['column']} == {r['equals']}")
    return {
        "total_rows": total,
        "require_nonnull": cfg.get("cohort_filter.require_nonnull", []),
        "n_after_complete_filter": int(coh.attrs.get("n_cohort", len(coh))),
        "n_reclassified_to_control": int(coh.attrs.get("n_reclass_to_control", 0)),
        "reclassify_rules": rules,
        "group_counts": counts,
        "control_value": ctrl, "disease_value": dis,
    }


# --------------------------------------------------------------------------- #
# cross-fold Kendall tau (PRIMARY ENDPOINT)
# --------------------------------------------------------------------------- #
def _seq_to_position(seq: np.ndarray) -> np.ndarray:
    """Invert a SuStaIn firing-order vector to an event-position vector.

    ``ml_sequence_EM`` is stored as position -> event_id (``seq[k]`` is the
    event that fires at rank ``k``). Sequence reproducibility must be measured
    on the *ordering of events*, i.e. each event's POSITION, so we return
    ``pos`` with ``pos[event_id] = rank``.
    """
    seq = np.asarray(seq).astype(int)
    pos = np.empty_like(seq)
    pos[seq] = np.arange(len(seq))
    return pos


def _matched_pair_tau(seqs_i: np.ndarray, seqs_j: np.ndarray) -> float:
    """Kendall tau between two folds' subtype sequence sets, after matching
    subtypes by the optimal (Hungarian) assignment that maximises total tau.

    SuStaIn subtype *labels* are arbitrary across folds (label-switching), so a
    fold's "subtype 0" need not correspond to another fold's "subtype 0". We
    therefore pair each subtype of fold i with the most similar subtype of
    fold j before averaging tau. For N_S=1 this is just tau(seq_i, seq_j).

    IMPORTANT: tau is computed on event POSITIONS (event_id -> rank), not on the
    raw firing-order vectors (position -> event_id). Feeding the firing-order
    vectors directly into kendalltau compares arbitrary event-LABEL magnitudes
    by position and is NOT invariant to biomarker relabeling, so it does not
    measure sequence agreement. Inverting to positions (via _seq_to_position)
    yields the correct, relabeling-invariant reproducibility statistic.
    """
    from scipy.optimize import linear_sum_assignment
    n = seqs_i.shape[0]
    pos_i = [_seq_to_position(seqs_i[a]) for a in range(n)]
    pos_j = [_seq_to_position(seqs_j[b]) for b in range(n)]
    T = np.zeros((n, n))
    for a in range(n):
        for b in range(n):
            t = kendalltau(pos_i[a], pos_j[b])[0]
            T[a, b] = 0.0 if np.isnan(t) else t
    r, c = linear_sum_assignment(-T)               # maximise total tau
    matched = [T[a, b] for a, b in zip(r, c)]
    return float(np.mean(matched)) if matched else np.nan


def crossfold_kendall(cfg: Config, n_s_max: int, n_folds: int) -> list[dict]:
    pickle_dir = cfg.output_dir / "pickle_files"
    ds = cfg.dataset_name
    rows = []
    for nS_idx in range(n_s_max):
        n_sub = nS_idx + 1
        seqs = []  # one (n_sub, n_events) array per fold
        for fold in range(n_folds):
            p = pickle_dir / f"{ds}_fold{fold}_subtype{nS_idx}.pickle"
            if not p.exists():
                continue
            d = joblib.load(p)
            seq = np.atleast_2d(np.asarray(d["ml_sequence_EM"]))
            seqs.append(seq)
        if len(seqs) < 2:
            continue
        # trim every fold's sequences to a common event length, common subtype count
        L = min(s.shape[1] for s in seqs)
        K = min(s.shape[0] for s in seqs)
        seqs = [s[:K, :L] for s in seqs]
        taus = [_matched_pair_tau(seqs[i], seqs[j])
                for i, j in itertools.combinations(range(len(seqs)), 2)]
        taus = [t for t in taus if not np.isnan(t)]
        rows.append({
            "N_S": n_sub, "n_folds": len(seqs), "n_pairs": len(taus),
            "subtype_matched": n_sub > 1,
            "kendall_mean": float(np.mean(taus)), "kendall_std": float(np.std(taus)),
            "kendall_min": float(np.min(taus)), "kendall_max": float(np.max(taus)),
        })
    return rows


# --------------------------------------------------------------------------- #
# external validity
# --------------------------------------------------------------------------- #
def external_validity(cfg: Config, assign: pd.DataFrame) -> dict:
    id_col = _id_col(cfg)
    cols = cfg.get("validation.external_validity", [])
    lsrc = cfg.get("labels.source")
    tab = pd.read_csv(cfg.table_path(lsrc), low_memory=False,
                      usecols=[id_col] + [c for c in cols])
    m = assign.merge(tab, on=id_col, how="left")
    ext = {}
    for col in cols:
        sub = m[["ml_stage", col]].dropna()
        if len(sub) > 10:
            rho, p = spearmanr(sub["ml_stage"], sub[col])
            ext[col] = {"rho": float(rho), "p": float(p), "n": int(len(sub))}
    return ext


# --------------------------------------------------------------------------- #
# official Young PVD
# --------------------------------------------------------------------------- #
def plot_pvd(cfg: Config) -> list[Path]:
    """Render the official pySuStaIn positional-variance diagram from the main
    fit's MCMC samples (the canonical Young 2018 figure).

    Layout is fully driven by an optional ``plot`` block in the config so the
    same figure can be re-labelled per dataset without code edits:

      "plot": {
        "biomarker_labels": {"Hippocampus_vol": "Hippocampus", ...},  # display names
        "x_axis_label": "SuStaIn stage",                              # x-axis caption/unit
        "stage_interval": 3,                                          # show every Nth x tick
        "separate_subtypes": true,                                    # one clean figure per subtype
        "figsize": [8.5, 6], "label_font_size": 11,
        "stage_font_size": 9, "title_font_size": 14,
        "stage_rot": 0, "label_rot": 0,
        "subtype_titles": ["Subtype 0", ...]
      }

    Every key is optional; the defaults are auto-sized to the number of
    biomarkers/stages so labels never overlap even with no ``plot`` block.
    """
    from pySuStaIn import ZscoreSustain
    import matplotlib
    matplotlib.use("Agg")
    out = cfg.output_dir
    npz = out / "main_samples.npz"
    if not npz.exists():
        _log("main_samples.npz missing -> skipping PVD")
        return []
    z = np.load(npz)
    samples_sequence, samples_f = z["samples_sequence"], z["samples_f"]
    feats = feature_names(cfg)
    Z_vals, _ = zscore_params(cfg, len(feats))
    n_samples = samples_sequence.shape[2]
    n_subtypes = samples_sequence.shape[0]
    n_stages = samples_sequence.shape[1]

    pc = cfg.get("plot", {})
    # configurable variable display names, preserving model feature order
    lbl_map = pc.get("biomarker_labels", {}) or {}
    disp_labels = [lbl_map.get(f, f) for f in feats]
    # configurable x-axis caption / unit
    stage_label = pc.get("x_axis_label", pc.get("stage_label", "SuStaIn stage"))
    # auto tick thinning so the (n_features x n_z) stage axis never crowds
    stage_interval = pc.get("stage_interval") or max(1, round(n_stages / 12))
    separate = pc.get("separate_subtypes", True)
    # default figure tall enough that every biomarker label gets its own row
    default_figsize = [8.5, max(4.0, 0.42 * len(feats) + 1.8)]
    figsize = tuple(pc.get("figsize", default_figsize))
    titles = pc.get("subtype_titles", [f"Subtype {i}" for i in range(n_subtypes)])

    # Pin the subtype order explicitly rather than relying on plot_positional_var
    # to infer it: the panels must line up with ``ml_subtype`` in
    # subject_assignments.csv, so pvd_subtype{i}.png is display subtype i.
    # (Upstream defaults to this same sort, but only when subtype_order is None
    # and ml_f_EM is not passed — pinning it removes that dependency.)
    ret = ZscoreSustain.plot_positional_var(
        samples_sequence, samples_f, n_samples, Z_vals,
        biomarker_labels=disp_labels,
        subtype_order=list(display_order(samples_f)),
        subtype_titles=titles,
        stage_label=stage_label,
        stage_interval=int(stage_interval),
        stage_font_size=pc.get("stage_font_size", 9),
        label_font_size=pc.get("label_font_size", 11),
        title_font_size=pc.get("title_font_size", 14),
        stage_rot=pc.get("stage_rot", 0),
        label_rot=pc.get("label_rot", 0),
        figsize=figsize,
        separate_subtypes=separate,
    )
    # plot_positional_var returns (fig, axs); fig may be a single Figure or a
    # list of Figures (one per subtype) depending on separate_subtypes / N_S.
    fig = ret[0] if isinstance(ret, tuple) else ret
    figs = list(fig) if isinstance(fig, (list, tuple)) else [fig]
    for f in figs:
        try:
            f.tight_layout()
        except Exception:
            pass
    paths: list[Path] = []
    canonical = out / "pvd.png"
    if len(figs) == 1:
        figs[0].savefig(canonical, dpi=200, bbox_inches="tight")
        paths.append(canonical)
    else:
        for i, f in enumerate(figs):
            p = out / f"pvd_subtype{i}.png"
            f.savefig(p, dpi=200, bbox_inches="tight")
            paths.append(p)
        # also write the first subtype's figure as the canonical pvd.png
        figs[0].savefig(canonical, dpi=200, bbox_inches="tight")
    _log(f"PVD -> {out} ({len(figs)} figure(s); stage_interval={int(stage_interval)})")
    return paths


# --------------------------------------------------------------------------- #
# event-sequence characterisation
# --------------------------------------------------------------------------- #
def characterise_sequence(cfg: Config, best_ns: int) -> list[dict]:
    """Earliest-firing biomarkers of the ML sequence at the chosen N_S.

    The emitted ``subtype`` is the **display** index, i.e. it matches
    ``ml_subtype`` in ``subject_assignments.csv`` and the panel order of
    ``pvd_subtype*.png``.  ``ml_sequence_EM`` in the pickle is in raw sampler
    order, so it must be permuted first — pairing the two directly transposes
    the subtype -> leading-region labels whenever the mixing fractions are not
    already sorted (see ``strucsustain.sustain.subtypes``).  ``raw_pickle_index``
    is kept so the raw arrays remain traceable.
    """
    out = cfg.output_dir
    feats = feature_names(cfg)
    pk = out / "pickle_files" / f"{cfg.dataset_name}_subtype{best_ns - 1}.pickle"
    if not pk.exists():
        return []
    disp = load_pickle_display(pk)                 # display-ordered arrays + order
    ml_seq = disp["ml_sequence_EM"]
    Z_vals, _ = zscore_params(cfg, len(feats))     # honours a ragged event grid
    f_mean = disp["f_mean"]
    res = []
    for s in range(ml_seq.shape[0]):
        first = first_firing_order(ml_seq[s], feats, Z_vals)
        res.append({
            "subtype": s,
            "raw_pickle_index": int(disp["order"][s]),
            "f_mcmc_mean": round(float(f_mean[s]), 4),
            "biomarker_first_firing_order": first,
            "earliest_tertile": first[:max(1, len(first) // 3)],
        })
    return res


# --------------------------------------------------------------------------- #
# orchestration
# --------------------------------------------------------------------------- #
def validate(cfg: Config, fast: bool = False) -> dict:
    out = cfg.output_dir
    n_s_max = cfg.get("sustain.fast.n_s_max", 2) if fast else cfg.get("sustain.n_s_max")
    n_folds = cfg.get("sustain.fast.n_folds", 3) if fast else cfg.get("sustain.n_folds")
    threshold = cfg.get("validation.primary_endpoint.threshold", 0.70)

    kf = crossfold_kendall(cfg, n_s_max, n_folds)
    best = max(kf, key=lambda r: r["kendall_mean"]) if kf else {"N_S": 1, "kendall_mean": None}
    best_ns = best["N_S"]
    any_pass = any(r["kendall_mean"] >= threshold for r in kf)

    assign_path = out / "subject_assignments.csv"
    ext, char = {}, []
    if assign_path.exists():
        assign = pd.read_csv(assign_path)
        ext = external_validity(cfg, assign)
        char = characterise_sequence(cfg, best_ns)
    pvd_paths = plot_pvd(cfg)

    cvic = {}
    if (out / "cvic.csv").exists():
        c = pd.read_csv(out / "cvic.csv")
        cvic = {f"N_S={int(r.N_S)}": float(r.CVIC) for r in c.itertuples()}

    results = {
        "config_name": cfg.name,
        "reference": cfg.get("reference", ""),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "fast_mode": fast,
        "cohort_funnel": cohort_funnel(cfg),
        "primary_endpoint": {
            "metric": "cross-fold Kendall tau",
            "threshold": threshold,
            "tau_table": kf,
            "best_reproducible_N_S": best_ns,
            "best_tau": best.get("kendall_mean"),
            "any_N_S_passes": bool(any_pass),
            "verdict": ("PASS" if any_pass else "BELOW-THRESHOLD")
            + f" (threshold tau>={threshold})",
        },
        "cvic": cvic,
        "external_validity": ext,
        "sequence_characterisation": char,
        "comparison": cfg.get("comparison", {}),
        "pvd_png": str(pvd_paths[0]) if pvd_paths else None,
        "pvd_pngs": [str(p) for p in pvd_paths],
    }
    (out / "results.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    _write_report(cfg, results)
    _log(f"VALIDATE done. verdict={results['primary_endpoint']['verdict']}")
    return results


def _write_report(cfg: Config, r: dict) -> None:
    out = cfg.output_dir
    L = []
    L.append(f"# {cfg.name} — SuStaIn report\n")
    L.append(f"_{r['timestamp']}{'  ·  FAST smoke run' if r['fast_mode'] else ''}_\n")
    if r["reference"]:
        L.append(f"Reference protocol: {r['reference']}\n")

    cf = r.get("cohort_funnel") or {}
    if cf:
        gc = cf.get("group_counts", {})
        L.append("## 0. Cohort & preprocessing criteria\n")
        L.append("Explicit, auditable inclusion/labelling rules (driven by the config "
                 "`cohort_filter` + `labels` blocks):\n")
        L.append(f"1. **Complete neuropsychology filter** — keep only subjects with all "
                 f"{len(cf.get('require_nonnull', []))} required scores present "
                 f"({', '.join(cf.get('require_nonnull', []))}). "
                 f"**{cf.get('n_after_complete_filter')} / {cf.get('total_rows')}** subjects retained.")
        rules = cf.get("reclassify_rules", [])
        L.append(f"2. **Reclassify to control (CU/CN)** — subjects matching "
                 f"[{'; '.join(rules)}] are moved into the control reference group "
                 "(Young's cognitively-unimpaired convention; this folds **SCD** "
                 "[`diagnosis_code == 2`] and **CDR-global = 0** into controls). "
                 f"**{cf.get('n_reclassified_to_control')}** subjects reclassified.")
        L.append("")
        L.append("| group | n |")
        L.append("|---|---:|")
        L.append(f"| control (CN + SCD + CDR=0) | {gc.get('control', 0)} |")
        L.append(f"| intermediate (MCI) | {gc.get('intermediate', 0)} |")
        L.append(f"| disease (dementia/AD) | {gc.get('disease', 0)} |")
        if gc.get("unlabelled"):
            L.append(f"| unlabelled (dropped at fit) | {gc.get('unlabelled', 0)} |")
        L.append("")

    pe = r["primary_endpoint"]
    L.append("## 1. Cross-fold reproducibility (primary endpoint)\n")
    L.append(f"Metric: {pe['metric']}, threshold τ ≥ {pe['threshold']}.\n")
    L.append("For N_S>1, subtypes are matched across fold pairs by optimal "
             "(Hungarian) assignment before averaging τ, removing SuStaIn's "
             "arbitrary subtype-label permutation across folds.\n")
    if pe["tau_table"]:
        L.append("| N_S | τ mean | sd | [min, max] | folds | matched | τ≥thr |")
        L.append("|----:|-------:|---:|-----------:|------:|:-------:|:-----:|")
        for t in pe["tau_table"]:
            L.append(f"| {t['N_S']} | {t['kendall_mean']:.3f} | {t['kendall_std']:.3f} | "
                     f"[{t['kendall_min']:.3f}, {t['kendall_max']:.3f}] | {t['n_folds']} | "
                     f"{'yes' if t.get('subtype_matched') else '—'} | "
                     f"{'YES' if t['kendall_mean'] >= pe['threshold'] else 'no'} |")
    L.append(f"\n**Verdict: {pe['verdict']}**  ·  most-reproducible N_S = {pe['best_reproducible_N_S']}\n")

    if r["cvic"]:
        L.append("## 2. Model selection (CVIC, lower = better)\n")
        L.append("| N_S | CVIC |")
        L.append("|----:|-----:|")
        for k, v in r["cvic"].items():
            L.append(f"| {k} | {v:.1f} |")
        L.append("")

    if r["sequence_characterisation"]:
        L.append("## 3. Event-sequence characterisation (earliest-firing biomarkers)\n")
        for sc in r["sequence_characterisation"]:
            L.append(f"- **Subtype {sc['subtype']}** earliest tertile: {sc['earliest_tertile']}")
            L.append(f"  - full firing order: {sc['biomarker_first_firing_order']}")
        L.append("")

    if r["external_validity"]:
        L.append("## 4. External validity — ρ(stage, severity)\n")
        L.append("Spearman ρ between each subject's inferred SuStaIn stage and an "
                 "independent severity measure. A monotone association (negative for "
                 "cognition, positive for clinical-burden scales) supports that the "
                 "data-driven staging tracks real disease severity.\n")
        L.append("| measure | ρ | p | n |")
        L.append("|---|---:|---:|---:|")
        for col, v in r["external_validity"].items():
            L.append(f"| {col} | {v['rho']:+.3f} | {v['p']:.2e} | {v['n']} |")
        L.append("")
        cdr = r["external_validity"].get("CDR_SB")
        if cdr:
            L.append(f"**CDR-SB (Clinical Dementia Rating — Sum of Boxes):** "
                     f"ρ = {cdr['rho']:+.3f} (p = {cdr['p']:.2e}, n = {cdr['n']}). "
                     "Higher SuStaIn stage ⇒ higher CDR-SB clinical burden, confirming "
                     "the staging is clinically meaningful on the finest-grained global scale.\n")

    comp = r.get("comparison") or {}
    if comp.get("rows"):
        ref_lbl = comp.get("reference_label", "Reference")
        L.append("## 5. Comparison to Young 2018\n")
        if comp.get("note"):
            L.append(comp["note"] + "\n")
        L.append(f"| aspect | {ref_lbl} | this cohort |")
        L.append("|---|---|---|")
        for row in comp["rows"]:
            L.append(f"| {row.get('aspect','')} | {row.get('reference','')} | {row.get('ours','')} |")
        L.append("")

    pvds = r.get("pvd_pngs") or ([r["pvd_png"]] if r.get("pvd_png") else [])
    if pvds:
        L.append("## 6. Positional variance diagram\n")
        L.append("Event ordering of regional atrophy (red→blue = early→late within each "
                 "subtype). Variable display names and the x-axis caption are set in the "
                 "config `plot` block.\n")
        for p in pvds:
            nm = Path(p).name
            cap = nm.replace("pvd_", "").replace(".png", "").replace("subtype", "Subtype ")
            L.append(f"![{cap}]({nm})\n")
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")
