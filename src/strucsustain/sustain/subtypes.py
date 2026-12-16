"""Single source of truth for pySuStaIn's two subtype index systems.

pySuStaIn hands back two *differently indexed* views of the same fit and never
reconciles them:

* **raw order** — ``samples_sequence``, ``samples_f``, ``ml_sequence_EM``,
  ``ml_f_EM``.  This is the order the sampler produced the subtypes in.
* **display order** — ``ml_subtype``, ``prob_subtype``, ``prob_ml_stage``, and
  every panel of ``plot_positional_var``.  ``subtype_and_stage_individuals``
  sorts the subtype axis by descending mean mixing fraction
  (``ix = np.argsort(np.mean(samples_f, 1))[::-1]``) *before* computing the
  per-subject probabilities, and ``plot_positional_var`` applies the same sort
  internally when ``subtype_order`` is None.

So ``samples_sequence[k]`` is **not** the sequence of the subjects with
``ml_subtype == k`` unless the permutation happens to be the identity (it is for
N_S=1, and only by luck otherwise).  Mixing the two produced a real reporting
defect in this project: subtype -> leading-region labels were transposed in the
N_S=2/3/4 SNSB correlation tables (see
``analysis_young2018_repro_C1_1214/reports/snsb_subtype_audit/``).

Anything that pairs a sequence with subject-level assignments MUST go through
``display_order`` / ``to_display`` / ``load_display`` here.

Nothing in this module reads or writes fit outputs destructively; the
permutation is recomputed from ``samples_f``, so it also recovers the correct
mapping for fits that were run before this module existed.
"""
from __future__ import annotations

from pathlib import Path

import joblib  # loads ONLY pickles this pipeline wrote; never external input
import numpy as np

__all__ = ["display_order", "to_display", "load_display", "load_pickle_display",
           "event_biomarker_index", "first_firing_order"]


def display_order(samples_f: np.ndarray) -> np.ndarray:
    """Raw subtype indices in display order.

    ``display_order(samples_f)[j]`` is the raw index of display subtype ``j``,
    i.e. of the subjects whose ``ml_subtype == j``.  Identical to the sort
    pySuStaIn applies in ``subtype_and_stage_individuals`` and
    ``plot_positional_var``.
    """
    return np.argsort(np.mean(np.asarray(samples_f), axis=1))[::-1]


def to_display(samples_sequence: np.ndarray,
               samples_f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reorder the subtype axis of ``(samples_sequence, samples_f)`` to display order.

    Returns ``(seq_display, f_display, order)`` where ``order`` is the
    permutation from :func:`display_order`, kept so callers can still report the
    raw pickle index for traceability.
    """
    order = display_order(samples_f)
    return np.asarray(samples_sequence)[order], np.asarray(samples_f)[order], order


def load_pickle_display(pickle_path: str | Path) -> dict:
    """Load a pySuStaIn fit pickle and return its arrays in *display* order.

    Keys: ``samples_sequence``, ``samples_f``, ``ml_sequence_EM``, ``ml_f_EM``
    (all display-ordered), plus ``order`` (display -> raw index) and ``f_mean``
    (display-ordered mean mixing fraction).
    """
    d = joblib.load(Path(pickle_path))
    seq, f, order = to_display(d["samples_sequence"], d["samples_f"])
    out = {"samples_sequence": seq, "samples_f": f, "order": order,
           "f_mean": np.mean(f, axis=1)}
    if "ml_sequence_EM" in d:
        out["ml_sequence_EM"] = np.asarray(d["ml_sequence_EM"])[order]
    if "ml_f_EM" in d:
        out["ml_f_EM"] = np.asarray(d["ml_f_EM"]).ravel()[order]
    return out


def load_display(npz_path: str | Path) -> dict:
    """Same as :func:`load_pickle_display` but for a ``main_samples.npz``.

    Honours a stored ``subtype_order`` if present (written by newer runs of
    :func:`strucsustain.sustain.fit.run_main`) and otherwise recomputes it, so old
    and new outputs behave identically.
    """
    z = np.load(Path(npz_path))
    seq, f, order = to_display(z["samples_sequence"], z["samples_f"])
    if "subtype_order" in z.files:
        stored = np.asarray(z["subtype_order"])
        if not np.array_equal(stored, order):      # pragma: no cover - defensive
            raise ValueError(f"stored subtype_order {stored} disagrees with "
                             f"samples_f-derived order {order}")
    return {"samples_sequence": seq, "samples_f": f, "order": order,
            "f_mean": np.mean(f, axis=1)}


def event_biomarker_index(Z_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Canonical event -> (biomarker index, z threshold) map for ZscoreSustain.

    ``ZscoreSustain`` builds ``stage_zscore = Z_vals.T.flatten()``, so the
    **z-level is the major axis and the biomarker the minor one**: for a full
    (non-ragged) grid, event ``e`` belongs to biomarker ``e % n_biomarkers`` —
    *not* ``e // n_z``.  Zero entries mark events excluded by a ragged
    per-feature grid and are dropped, exactly as ``plot_positional_var`` does.
    """
    Z_vals = np.asarray(Z_vals, float)
    M, N_z = Z_vals.shape
    stage_zscore = Z_vals.T.flatten()
    keep = np.nonzero(stage_zscore)[0]
    stage_biomarker = np.tile(np.arange(M), (N_z,))[keep]
    return stage_biomarker, stage_zscore[keep]


def first_firing_order(sequence: np.ndarray, feats: list[str],
                       Z_vals: np.ndarray) -> list[str]:
    """Biomarkers ordered by the position of their *first* event in ``sequence``.

    ``sequence`` is one row of an event-order array (MAP/EM or a single MCMC
    sample) already in the caller's chosen subtype indexing.
    """
    stage_biomarker, _ = event_biomarker_index(Z_vals)
    seen: dict[str, int] = {}
    for rank, e in enumerate(np.asarray(sequence).astype(int)):
        seen.setdefault(feats[stage_biomarker[e]], rank)
    return [f for f, _ in sorted(seen.items(), key=lambda kv: kv[1])]
