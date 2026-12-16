"""Effect sizes and percentile-bootstrap confidence intervals.

The intervals resample participants with the fitted subtype and stage held fixed. They do not
carry the uncertainty of the model fit itself, so they understate the total uncertainty.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata, spearmanr


def spearman(x, y) -> tuple[float, int]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    return (float(spearmanr(x[ok], y[ok])[0]) if ok.sum() > 2 else float("nan")), int(ok.sum())


def cliffs_delta(lo, hi) -> float:
    """Cliff's delta, positive when ``hi`` tends to exceed ``lo``."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    r = rankdata(np.concatenate([lo, hi]))
    n1, n2 = len(lo), len(hi)
    u_hi = r[n1:].sum() - n2 * (n2 + 1) / 2.0
    return float(2.0 * u_hi / (n1 * n2) - 1.0)


def onset_stage(stage, score, n_events: int, bandwidth: float = 3.0, impaired_below: float = -1.5,
                min_n_eff: float = 10.0, onset_proportion: float = 0.5) -> float:
    """Stage at which the kernel-weighted proportion of impaired participants first reaches a threshold.

    For each stage k, participants are weighted by a Gaussian kernel of ``bandwidth`` centred on k.
    Stages with an effective sample size below ``min_n_eff`` are skipped. The onset stage is the
    first stage, linearly interpolated, at which the weighted proportion with
    ``score < impaired_below`` reaches ``onset_proportion``. NaN if it never does.
    """
    stage, score = np.asarray(stage, float), np.asarray(score, float)
    ok = ~np.isnan(score)
    st, z = stage[ok], score[ok]
    ks = np.arange(0, n_events + 1, dtype=float)
    w = np.exp(-0.5 * ((st[None, :] - ks[:, None]) / bandwidth) ** 2)
    sw, sw2 = w.sum(1), (w ** 2).sum(1)
    neff = np.where(sw2 > 0, sw ** 2 / np.where(sw2 > 0, sw2, 1), 0.0)
    p = (w * (z < impaired_below)[None, :]).sum(1) / np.where(sw > 0, sw, 1)
    p = np.where(neff < min_n_eff, np.nan, p)
    v = ~np.isnan(p)
    if v.sum() < 2:
        return float("nan")
    kk, pp = ks[v], p[v]
    hit = np.nonzero(pp >= onset_proportion)[0]
    if not hit.size:
        return float("nan")
    i = int(hit[0])
    if i == 0:
        return float(kk[0])
    x0, x1, y0, y1 = kk[i - 1], kk[i], pp[i - 1], pp[i]
    return float(x1) if y1 == y0 else float(x0 + (onset_proportion - y0) * (x1 - x0) / (y1 - y0))


def percentile_ci(values, level: float = 0.95) -> list[float | None]:
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if not len(v):
        return [None, None]
    a = (1 - level) / 2 * 100
    return [float(np.percentile(v, a)), float(np.percentile(v, 100 - a))]


def bootstrap(statistic, n: int, n_boot: int = 2000, seed: int = 42, strata=None) -> np.ndarray:
    """``statistic(index_array)`` evaluated on ``n_boot`` resamples of ``range(n)``.

    ``strata``: optional array of length n; resampling is then done within each stratum.
    """
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    if strata is None:
        for b in range(n_boot):
            out[b] = statistic(rng.integers(0, n, n))
    else:
        strata = np.asarray(strata)
        groups = [np.nonzero(strata == s)[0] for s in np.unique(strata)]
        for b in range(n_boot):
            out[b] = statistic(np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups]))
    return out


def holm(p_values) -> np.ndarray:
    """Holm-adjusted P values, in the order given."""
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[order])
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out
