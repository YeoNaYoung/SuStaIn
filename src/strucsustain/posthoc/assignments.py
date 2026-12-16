"""Subtype and stage of each participant for a chosen number of subtypes."""
from __future__ import annotations

from pathlib import Path

import joblib  # reads only pickles written by this pipeline's own fit
import numpy as np
import pandas as pd


def load_assignments(output_dir: str | Path, dataset_name: str, n_subtypes: int,
                     id_column: str = "subject_id") -> pd.DataFrame:
    """Rows of ``input_zscored.csv`` with ``ml_subtype``, ``prob_ml_subtype``, ``ml_stage`` added.

    pySuStaIn writes one pickle per number of subtypes; subtype indices in it follow the display
    order (largest mixing fraction first).
    """
    out = Path(output_dir)
    z = pd.read_csv(out / "input_zscored.csv", dtype={id_column: str}, low_memory=False)
    pk = out / "pickle_files" / f"{dataset_name}_subtype{n_subtypes - 1}.pickle"
    d = joblib.load(pk)
    n = len(z)
    for key in ("ml_subtype", "prob_ml_subtype", "ml_stage"):
        v = np.asarray(d[key]).reshape(-1)
        if len(v) != n:
            raise ValueError(f"{pk.name}: {key} has {len(v)} rows, input_zscored.csv has {n}")
        z[key] = v
    return z
