"""ZscoreSustain factory + the NaN-safe monkey-patch.

The patch on ``AbstractSustain.subtype_and_stage_individuals`` guards against
all-NaN probability rows that can occur with real (non-synthetic) data; it is
behaviourally identical to the upstream method otherwise. Importing this module
installs the patch process-wide (idempotent).
"""
from __future__ import annotations

import numpy as np
import numpy as _np

from pySuStaIn import ZscoreSustain
from pySuStaIn.AbstractSustain import AbstractSustain as _AS

from .config import Config


# ===================== NaN-safe subtype_and_stage_individuals ================ #
# Adapted from pySuStaIn (MIT licence, Copyright 2020 Leon Aksman, Peter Wijeratne);
# see THIRD_PARTY_NOTICES.md.
def _patched_sas(self, sustainData, samples_sequence, samples_f, N_samples):
    nSamples = sustainData.getNumSamples()
    N_S = samples_sequence.shape[0]
    nStages = samples_sequence.shape[1]
    if N_samples > samples_sequence.shape[2]:
        N_samples = samples_sequence.shape[2]
    select_samples = _np.round(_np.linspace(0, samples_sequence.shape[2] - 1, N_samples))
    ix = _np.argsort(_np.mean(samples_f, axis=1))[::-1]
    prob_subtype_stage = _np.zeros((nSamples, nStages + 1, N_S))
    prob_subtype = _np.zeros((nSamples, N_S))
    prob_stage = _np.zeros((nSamples, nStages + 1))
    for i in range(N_samples):
        sample = int(select_samples[i])
        this_S = samples_sequence[ix, :, sample]
        this_f = samples_f[ix, sample]
        _, _, total_prob_stage, total_prob_subtype, total_prob_subtype_stage = \
            self._calculate_likelihood(sustainData, this_S, this_f)
        total_prob_subtype = total_prob_subtype.reshape(len(total_prob_subtype), N_S)
        total_prob_subtype_norm = total_prob_subtype / _np.tile(
            _np.sum(total_prob_subtype, 1).reshape(len(total_prob_subtype), 1), (1, N_S))
        total_prob_stage_norm = total_prob_stage / _np.tile(
            _np.sum(total_prob_stage, 1).reshape(len(total_prob_stage), 1), (1, nStages + 1))
        total_prob_subtype_stage_norm = total_prob_subtype_stage / _np.tile(
            _np.sum(_np.sum(total_prob_subtype_stage, 1, keepdims=True), 2).reshape(nSamples, 1, 1),
            (1, nStages + 1, N_S))
        prob_subtype_stage = (i / (i + 1.0) * prob_subtype_stage) + (1.0 / (i + 1.0) * total_prob_subtype_stage_norm)
        prob_subtype = (i / (i + 1.0) * prob_subtype) + (1.0 / (i + 1.0) * total_prob_subtype_norm)
        prob_stage = (i / (i + 1.0) * prob_stage) + (1.0 / (i + 1.0) * total_prob_stage_norm)
    ml_subtype = _np.nan * _np.ones((nSamples, 1))
    prob_ml_subtype = _np.nan * _np.ones((nSamples, 1))
    ml_stage = _np.nan * _np.ones((nSamples, 1))
    prob_ml_stage = _np.nan * _np.ones((nSamples, 1))
    for i in range(nSamples):
        this_prob_subtype = _np.atleast_1d(_np.squeeze(prob_subtype[i, :]))
        if _np.sum(_np.isnan(this_prob_subtype)) == 0:
            this_subtype = _np.where(this_prob_subtype == _np.max(this_prob_subtype))
            try:
                ml_subtype[i] = this_subtype
            except Exception:
                ml_subtype[i] = this_subtype[0][0]
            if this_prob_subtype.size == 1 and this_prob_subtype == 1:
                prob_ml_subtype[i] = 1
            else:
                try:
                    prob_ml_subtype[i] = this_prob_subtype[this_subtype]
                except Exception:
                    prob_ml_subtype[i] = this_prob_subtype[this_subtype[0][0]]
        if _np.isnan(ml_subtype[i]):
            continue
        this_prob_stage = _np.squeeze(prob_subtype_stage[i, :, int(ml_subtype[i])])
        if _np.sum(_np.isnan(this_prob_stage)) == 0:
            this_stage = _np.where(this_prob_stage == _np.max(this_prob_stage))
            ml_stage[i] = this_stage[0][0]
            prob_ml_stage[i] = this_prob_stage[this_stage[0][0]]
    return ml_subtype, prob_ml_subtype, ml_stage, prob_ml_stage, prob_subtype, prob_stage, prob_subtype_stage


_AS.subtype_and_stage_individuals = _patched_sas


# ===================== factory =============================================== #
def zscore_params(cfg: Config, n_features: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-feature z-event thresholds and per-feature z-max.

    Default: uniform ``sustain.z_vals`` / ``sustain.z_max`` tiled over features.

    Young 2018 excluded z-score events reached by fewer than 10 subjects, and set
    z_max to 2/3/5 according to each biomarker's highest retained event. To express
    that, a config may pin an explicit ragged event grid instead:

      ``sustain.z_vals_per_feature``  M x N_z, 0 marks an excluded event
      ``sustain.z_max_per_feature``   length-M vector

    pySuStaIn drops zero entries natively (``IX_select = stage_zscore > 0``), so a
    zero row-entry removes exactly that one event from the model. Both keys are
    frozen literals in the config — never recomputed per fold — so every CV fold
    and the main fit share one identical event grid.
    """
    zpf = cfg.get("sustain.z_vals_per_feature", None)
    if zpf is None:
        z_vals = np.asarray(cfg.get("sustain.z_vals"), dtype=float)
        Z_vals = np.tile(z_vals, (n_features, 1))
    else:
        Z_vals = np.asarray(zpf, dtype=float)
        if Z_vals.shape[0] != n_features:
            raise ValueError(
                f"sustain.z_vals_per_feature has {Z_vals.shape[0]} rows, "
                f"expected one per feature ({n_features})")

    zmf = cfg.get("sustain.z_max_per_feature", None)
    if zmf is None:
        Z_max = np.full(n_features, float(cfg.get("sustain.z_max")))
    else:
        Z_max = np.asarray(zmf, dtype=float)
        if Z_max.shape != (n_features,):
            raise ValueError(
                f"sustain.z_max_per_feature has {Z_max.shape[0]} entries, "
                f"expected one per feature ({n_features})")

    bad = np.nonzero(Z_max <= Z_vals.max(axis=1))[0]
    if bad.size:
        raise ValueError(
            f"z_max must exceed the largest retained z-event for every feature; "
            f"violated at feature index/indices {bad.tolist()}")
    return Z_vals, Z_max


def make_sustain(cfg: Config, data: np.ndarray, biomarker_labels: list[str],
                 output_dir: str, dataset_name: str, n_mcmc: int,
                 fast: bool = False, use_parallel: bool | None = None) -> ZscoreSustain:
    """Construct a ZscoreSustain instance from config hyper-parameters.

    ``use_parallel`` overrides ``sustain.use_parallel_startpoints`` when given.
    Fold-parallel CV workers pass ``False`` so each fold runs single-process
    (SerialPool) — N fold-workers then map cleanly onto N physical cores instead
    of N x N_startpoints pool processes thrashing the machine.
    """
    M = data.shape[1]
    Z_vals, Z_max = zscore_params(cfg, M)
    startpoints = cfg.get("sustain.n_startpoints")
    n_s_max = cfg.get("sustain.n_s_max")
    seed = cfg.get("sustain.seed", 42)
    use_par = (cfg.get("sustain.use_parallel_startpoints", True)
               if use_parallel is None else use_parallel)
    if fast:
        startpoints = min(startpoints, cfg.get("sustain.fast.n_startpoints", 5))
        n_s_max = min(n_s_max, cfg.get("sustain.fast.n_s_max", 2))
    return ZscoreSustain(
        data=data, Z_vals=Z_vals, Z_max=Z_max, biomarker_labels=biomarker_labels,
        N_startpoints=startpoints, N_S_max=n_s_max,
        N_iterations_MCMC=n_mcmc, output_folder=output_dir,
        dataset_name=dataset_name, use_parallel_startpoints=use_par, seed=seed,
    )
