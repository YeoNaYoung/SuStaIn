"""Plain matplotlib figures. Each function takes arrays or a results dict and returns a Figure."""
from __future__ import annotations

import numpy as np


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def stage_by_group(stage, group, group_labels: dict | None = None, n_events: int | None = None):
    """Violin and box plot of stage in each ordered group, with group means as dots."""
    plt = _plt()
    stage, group = np.asarray(stage, float), np.asarray(group, float)
    levels = [v for v in np.unique(group[~np.isnan(group)])]
    data = [stage[group == v] for v in levels]
    fig, ax = plt.subplots(figsize=(1.8 * len(levels) + 1.5, 4))
    ax.violinplot(data, showextrema=False)
    ax.boxplot(data, widths=0.15, showfliers=False)
    ax.scatter(range(1, len(levels) + 1), [d.mean() for d in data], color="black", zorder=3, s=18)
    ax.set_xticks(range(1, len(levels) + 1))
    ax.set_xticklabels([f"{(group_labels or {}).get(v, f'{v:g}')}\n(n = {len(d)})" for v, d in zip(levels, data)])
    ax.set_ylabel("SuStaIn stage")
    if n_events:
        ax.set_ylim(-1, n_events + 1)
    fig.tight_layout()
    return fig


def onset_stages(posthoc: dict, subtype_names: dict | None = None):
    """Onset stage of each cognitive domain in each subtype, with bootstrap 95% intervals."""
    plt = _plt()
    by = posthoc["domain_onset_by_subtype"]
    subtypes = sorted(by)
    domains = list(next(iter(by.values())))
    fig, axes = plt.subplots(1, len(subtypes), figsize=(3.6 * len(subtypes), 3.2), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, subtypes):
        for i, d in enumerate(domains):
            e = by[s][d]
            x = e["onset_stage"]
            if x is None or (isinstance(x, float) and np.isnan(x)):
                continue
            lo, hi = e["ci95"]
            if lo is not None:
                ax.plot([lo, hi], [i, i], color="0.3", lw=1.5)
            ax.scatter([x], [i], color="black", zorder=3, s=22)
        ax.set_yticks(range(len(domains)))
        ax.set_yticklabels(domains)
        ax.set_xlabel("Onset stage")
        ax.set_title((subtype_names or {}).get(s, f"Subtype {s}"), fontsize=10)
        ax.invert_yaxis()
    fig.tight_layout()
    return fig


def model_order(tau_table: list[dict], cvic: dict, threshold: float | None = None):
    """Fold-minimum Kendall tau and CVIC against the number of subtypes."""
    plt = _plt()
    ns = [t["N_S"] for t in tau_table]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.5, 3.2))
    a.errorbar(ns, [t["kendall_mean"] for t in tau_table], yerr=[t["kendall_std"] for t in tau_table],
               fmt="o-", color="0.4", label="mean ± SD")
    a.plot(ns, [t["kendall_min"] for t in tau_table], "s--", color="black", label="fold minimum")
    if threshold is not None:
        a.axhline(threshold, color="0.6", lw=0.8)
    a.set_xlabel("Number of subtypes")
    a.set_ylabel("Cross-fold Kendall τ")
    a.set_xticks(ns)
    a.legend(frameon=False, fontsize=8)
    b.plot(ns, [cvic.get(f"N_S={n}") for n in ns], "o-", color="black")
    b.set_xlabel("Number of subtypes")
    b.set_ylabel("CVIC")
    b.set_xticks(ns)
    fig.tight_layout()
    return fig
