"""Check which hemisphere each ``rh.aparc.stats`` file was computed on.

DeepPrep 25.1.0 (``deepprep.nf``, process ``anat_parcstats``) passes the left white surface when
it writes ``rh.aparc.stats``. Affected files declare ``# hemi lh`` in their header, and their
GrayVol and ThickAvg values describe right-hemisphere labels measured on left-hemisphere geometry.

``audit`` counts the declared hemisphere over a manifest. To correct affected subjects, run
``scripts/recompute_rh_aparc_stats.sh`` inside the same container and build the cortical table
with ``--rh-stats-dir`` (see ``freesurfer.cortical_table``).
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd

from .freesurfer import parse_aparc_stats


def audit(manifest: pd.DataFrame) -> dict[str, int]:
    """{declared hemisphere of rh.aparc.stats: number of subjects}; 'missing' when the file is absent."""
    c: Counter = Counter()
    for r in manifest.itertuples():
        p = Path(r.recon_dir) / "stats" / "rh.aparc.stats"
        c[parse_aparc_stats(p)[2] or "undeclared" if p.exists() else "missing"] += 1
    return dict(c)
