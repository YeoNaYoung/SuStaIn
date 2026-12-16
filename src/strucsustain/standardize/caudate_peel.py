"""Boundary-targeted correction of the caudate label.

The caudate borders the lateral ventricle, and its automated label can include ventricular or
white-matter-hypointensity voxels. Whole-surface erosion removes healthy boundary voxels as well.
This correction removes only caudate voxels that are 6-connected to a leak source:

    lateral ventricle (4/43), inferior lateral ventricle (5/44), choroid plexus (31/63),
    CSF (24), background (0) and white-matter hypointensity (77).

``n_pass`` = 1 removes that shell once ("peel"); 2 repeats it on the result ("peel2").
Boundaries with white matter, putamen, pallidum, thalamus and accumbens are never removed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CAUDATE = {"Left-Caudate": 11, "Right-Caudate": 50}
LEAK_SIDE = {"Left-Caudate": (4, 5, 31), "Right-Caudate": (43, 44, 63)}
LEAK_ANY = (24, 0, 77)
_SHIFTS = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]


def _neighbor(arr: np.ndarray, off) -> np.ndarray:
    out = np.full_like(arr, -1)
    src, dst = [slice(None)] * 3, [slice(None)] * 3
    for ax, o in enumerate(off):
        if o > 0:
            src[ax], dst[ax] = slice(o, None), slice(None, -o)
        elif o < 0:
            src[ax], dst[ax] = slice(None, o), slice(-o, None)
    out[tuple(dst)] = arr[tuple(src)]
    return out


def _touching(labels_vol: np.ndarray, mask: np.ndarray, codes) -> np.ndarray:
    """Voxels of ``mask`` that are 6-connected to any label in ``codes``."""
    hit = np.zeros_like(mask)
    for off in _SHIFTS:
        nb = _neighbor(labels_vol, off)
        hit |= mask & np.isin(nb, list(codes))
    return hit


def peeled_caudate_voxels(seg: np.ndarray, structure: str, n_pass: int = 2) -> int:
    """Number of caudate voxels left after ``n_pass`` targeted peels. ``seg`` is the aseg label volume."""
    seg = seg.astype(np.int16)
    mask = seg == CAUDATE[structure]
    if not mask.any():
        return 0
    nz = np.nonzero(mask)
    sl = tuple(slice(max(0, int(a.min()) - 3), min(s, int(a.max()) + 4)) for a, s in zip(nz, seg.shape))
    sub, m = seg[sl].copy(), mask[sl]
    leak = list(LEAK_SIDE[structure]) + list(LEAK_ANY)
    for _ in range(n_pass):
        t = _touching(sub, m, leak)
        sub = np.where(t, 0, sub)          # removed voxels become background for the next pass
        m = m & ~t
    return int(m.sum())


def peel_table(manifest: pd.DataFrame, n_pass: int = 2) -> pd.DataFrame:
    """Per subject: corrected Left-/Right-Caudate volume in mm^3."""
    import nibabel as nib

    recs = []
    for r in manifest.itertuples():
        p = Path(r.recon_dir) / "mri" / "aseg.mgz"
        rec = {"subject_id": r.subject_id}
        if p.exists():
            img = nib.load(str(p))
            seg = np.asarray(img.dataobj)
            vox = float(np.prod(img.header.get_zooms()[:3]))
            for name in CAUDATE:
                rec[name] = peeled_caudate_voxels(seg, name, n_pass) * vox
        else:
            rec.update({name: np.nan for name in CAUDATE})
        recs.append(rec)
    return pd.DataFrame(recs)


def apply_peel(subcortical: pd.DataFrame, peel: pd.DataFrame) -> pd.DataFrame:
    """Copy of the subcortical table with the two caudate columns replaced by the corrected values."""
    out = subcortical.copy()
    p = peel.set_index("subject_id")
    for name in CAUDATE:
        out[name] = out["subject_id"].map(p[name])
    return out
