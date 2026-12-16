"""Read regional measures from a FreeSurfer-style reconstruction folder.

A reconstruction folder is expected to hold ``mri/aseg.mgz``, ``mri/transforms/talairach.xfm``,
``stats/brainvol.stats`` and ``stats/{lh,rh}.aparc.stats``. Subjects are listed in a manifest CSV
with the columns ``subject_id`` and ``recon_dir``; no path or identifier is written in this module.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ETIV_SCALE_MM3 = 1948.106e3   # FreeSurfer: eTIV = scale / |det(talairach 3x3)|

ASEG_LABELS = {
    17: "Left-Hippocampus", 53: "Right-Hippocampus",
    18: "Left-Amygdala", 54: "Right-Amygdala",
    10: "Left-Thalamus-Proper", 49: "Right-Thalamus-Proper",
    11: "Left-Caudate", 50: "Right-Caudate",
    12: "Left-Putamen", 51: "Right-Putamen",
    13: "Left-Pallidum", 52: "Right-Pallidum",
    26: "Left-Accumbens-area", 58: "Right-Accumbens-area",
    5: "Left-Inf-Lat-Vent", 44: "Right-Inf-Lat-Vent",
    4: "Left-Lateral-Ventricle", 43: "Right-Lateral-Ventricle",
    8: "Left-Cerebellum-Cortex", 47: "Right-Cerebellum-Cortex",
    28: "Left-VentralDC", 60: "Right-VentralDC",
}


def etiv_from_talairach(xfm_path: str | Path) -> float:
    """Estimated total intracranial volume (mm^3) from ``talairach.xfm``; NaN if unreadable."""
    path = Path(xfm_path)
    if not path.exists():
        return float("nan")
    m = re.search(r"Linear_Transform\s*=\s*([0-9eE.+\-\s]+);", path.read_text(encoding="utf-8"))
    if not m:
        return float("nan")
    nums = [float(x) for x in m.group(1).split()]
    if len(nums) < 12:
        return float("nan")
    det = float(np.linalg.det(np.array(nums[:12]).reshape(3, 4)[:, :3]))
    return float("nan") if abs(det) < 1e-12 else ETIV_SCALE_MM3 / abs(det)


def brainvol_measures(stats_path: str | Path) -> dict[str, float]:
    """``# Measure`` lines of ``brainvol.stats`` as {key: value}."""
    path = Path(stats_path)
    out: dict[str, float] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("# Measure"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4:
            try:
                out[parts[1]] = float(parts[-2])
            except ValueError:
                pass
    return out


def aseg_volumes(aseg_path: str | Path, labels: dict[int, str] | None = None) -> dict[str, float]:
    """Volume (voxel count x voxel volume, mm^3) of each label in ``aseg.mgz``."""
    import nibabel as nib

    labels = labels or ASEG_LABELS
    path = Path(aseg_path)
    if not path.exists():
        return {name: float("nan") for name in labels.values()}
    img = nib.load(str(path))
    data = np.asarray(img.dataobj)
    vox = float(np.prod(img.header.get_zooms()[:3]))
    return {name: float((data == code).sum() * vox) for code, name in labels.items()}


def parse_aparc_stats(stats_path: str | Path) -> tuple[dict[str, dict[str, float]], dict[str, float], str | None]:
    """Rows, header measures and the ``# hemi`` value of an ``aparc.stats`` file.

    Returns ({region: {"GrayVol": v, "ThickAvg": t}}, {measure: value}, hemi).
    """
    rows: dict[str, dict[str, float]] = {}
    meas: dict[str, float] = {}
    hemi = None
    for line in Path(stats_path).read_text(encoding="utf-8").splitlines():
        if line.startswith("# hemi"):
            hemi = line.split()[2]
        elif line.startswith("# Measure"):
            f = [x.strip() for x in line[len("# Measure"):].split(",")]
            try:
                meas[f[1]] = float(f[3])
            except (IndexError, ValueError):
                pass
        elif not line.startswith("#"):
            f = line.split()
            if len(f) >= 10:
                rows[f[0]] = {"GrayVol": float(f[3]), "ThickAvg": float(f[4])}
    return rows, meas, hemi


def read_manifest(manifest_csv: str | Path) -> pd.DataFrame:
    man = pd.read_csv(manifest_csv, dtype=str)
    missing = {"subject_id", "recon_dir"} - set(man.columns)
    if missing:
        raise ValueError(f"manifest lacks columns: {sorted(missing)}")
    if man["subject_id"].duplicated().any():
        raise ValueError("manifest has duplicated subject_id values")
    return man


def subcortical_table(manifest: pd.DataFrame, etiv_range: tuple[float, float] = (800e3, 2500e3)) -> pd.DataFrame:
    """One row per subject: aseg volumes, brainvol measures, eTIV.

    eTIV outside ``etiv_range`` (mm^3) is set to NaN and flagged in ``eTIV_outlier``.
    """
    recs = []
    for r in manifest.itertuples():
        d = Path(r.recon_dir)
        rec = {"subject_id": r.subject_id}
        rec.update(aseg_volumes(d / "mri" / "aseg.mgz"))
        rec.update(brainvol_measures(d / "stats" / "brainvol.stats"))
        rec["eTIV_talairach"] = etiv_from_talairach(d / "mri" / "transforms" / "talairach.xfm")
        recs.append(rec)
    df = pd.DataFrame(recs)
    lo, hi = etiv_range
    out = (df["eTIV_talairach"] < lo) | (df["eTIV_talairach"] > hi)
    df["eTIV_outlier"] = out.fillna(False)
    df.loc[out.fillna(False), "eTIV_talairach"] = np.nan
    return df


def cortical_table(manifest: pd.DataFrame, rh_stats_dir: str | Path | None = None,
                   require_rh_hemi: bool = True) -> pd.DataFrame:
    """One row per subject: ``{lh,rh}_<region>_{GrayVol,ThickAvg}`` from the Desikan-Killiany stats.

    ``rh_stats_dir``: folder holding recomputed ``<subject_id>/rh.aparc.stats`` files (see
    ``rh_aparc.py``). When given, right-hemisphere values are read from there.
    ``require_rh_hemi``: raise if a right-hemisphere file does not declare ``# hemi rh``. Some
    DeepPrep releases compute ``rh.aparc.stats`` on the left surfaces; such files declare ``# hemi lh``.
    """
    recs = []
    for r in manifest.itertuples():
        d = Path(r.recon_dir)
        rec = {"subject_id": r.subject_id}
        for hemi in ("lh", "rh"):
            p = d / "stats" / f"{hemi}.aparc.stats"
            if hemi == "rh" and rh_stats_dir is not None:
                p = Path(rh_stats_dir) / r.subject_id / "rh.aparc.stats"
            rows, _meas, declared = parse_aparc_stats(p)
            if hemi == "rh" and require_rh_hemi and declared != "rh":
                raise ValueError(
                    f"right-hemisphere stats of one subject declare '# hemi {declared}'. "
                    "Recompute them on the right surfaces (scripts/recompute_rh_aparc_stats.sh) "
                    "and pass --rh-stats-dir, or pass --allow-rh-mismatch to keep them.")
            for region, v in rows.items():
                rec[f"{hemi}_{region}_GrayVol"] = v["GrayVol"]
                rec[f"{hemi}_{region}_ThickAvg"] = v["ThickAvg"]
        recs.append(rec)
    return pd.DataFrame(recs)
