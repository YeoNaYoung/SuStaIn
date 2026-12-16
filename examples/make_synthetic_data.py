"""Write a small SYNTHETIC dataset so every stage can be run without real data.

    python examples/make_synthetic_data.py --out examples/synthetic --n 150

Everything is drawn from random numbers. Subject identifiers are ``sub-S0001`` ... and stand for no
real person. The folder holds
    recon/<id>/mri/aseg.mgz, mri/transforms/talairach.xfm, stats/{lh,rh}.aparc.stats, stats/brainvol.stats
    manifest.csv        subject_id, recon_dir
    clinical.csv        subject_id, age, sex, edu, diagnosis_code, target, CDR_global, MMSE, CDR_SB,
                        site, target_binary, five domain z-scores
"""
from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

DK = ["bankssts", "caudalanteriorcingulate", "caudalmiddlefrontal", "cuneus", "entorhinal", "fusiform",
      "inferiorparietal", "inferiortemporal", "isthmuscingulate", "lateraloccipital", "lateralorbitofrontal",
      "lingual", "medialorbitofrontal", "middletemporal", "parahippocampal", "paracentral", "parsopercularis",
      "parsorbitalis", "parstriangularis", "pericalcarine", "postcentral", "posteriorcingulate", "precentral",
      "precuneus", "rostralanteriorcingulate", "rostralmiddlefrontal", "superiorfrontal", "superiorparietal",
      "superiortemporal", "supramarginal", "frontalpole", "temporalpole", "transversetemporal", "insula"]
# left aseg label -> radius of a sphere in voxels; RIGHT gives the matching right label
SUB = {17: 5, 18: 4, 10: 6, 11: 5, 12: 6, 13: 4, 26: 3}
RIGHT = {17: 53, 18: 54, 10: 49, 11: 50, 12: 51, 13: 52, 26: 58}
DOMAINS = ["Attention", "Language", "Visuospatial", "Memory", "Frontal"]


def aseg_volume(rng, severity: float) -> np.ndarray:
    seg = np.full((64, 64, 64), 2, dtype=np.int16)          # white matter everywhere
    seg[:2] = seg[-2:] = 0                                  # a little background
    xx, yy, zz = np.mgrid[:64, :64, :64]
    for k, (code, radius) in enumerate(SUB.items()):
        # sphere whose radius varies between people and shrinks with severity
        r = radius * (1 - 0.15 * severity * rng.uniform(0.5, 1.5)) * rng.normal(1, 0.05)
        cy = 8 + 8 * k
        for lab, cx in ((code, 20), (RIGHT[code], 44)):
            seg[(xx - cx) ** 2 + (yy - cy) ** 2 + (zz - 32) ** 2 <= r ** 2] = lab
    # ventricles next to the caudate (label 11 / 50 at k = 3) so the boundary correction has work to do
    cy = 8 + 8 * 3
    seg[24:26, cy - 3:cy + 3, 29:35] = 4
    seg[38:40, cy - 3:cy + 3, 29:35] = 43
    return seg


def write_recon(d: Path, rng, severity: float, rh_bug: bool) -> None:
    (d / "mri" / "transforms").mkdir(parents=True, exist_ok=True)
    (d / "stats").mkdir(parents=True, exist_ok=True)
    nib.save(nib.MGHImage(aseg_volume(rng, severity), np.eye(4)), str(d / "mri" / "aseg.mgz"))
    s = rng.normal(1.08, 0.05)
    (d / "mri" / "transforms" / "talairach.xfm").write_text(
        "MNI Transform File\n\nTransform_Type = Linear;\nLinear_Transform =\n"
        f"{s:.6f} 0 0 0\n0 {s:.6f} 0 0\n0 0 {s:.6f} 0;\n")
    (d / "stats" / "brainvol.stats").write_text(
        "# Measure BrainSeg, BrainSegVol, Brain Segmentation Volume, 1100000.0, mm^3\n")
    for hemi in ("lh", "rh"):
        lines = [f"# hemi {'lh' if (hemi == 'rh' and rh_bug) else hemi}",
                 "# Measure Cortex, MeanThickness, Mean Thickness, 2.4, mm"]
        for i, reg in enumerate(DK):
            vol = (2000 + 150 * i) * (1 - 0.12 * severity * rng.uniform(0.5, 1.5)) * rng.normal(1, 0.06)
            lines.append(f"{reg} 1000 700 {vol:.0f} {2.5 - 0.2 * severity:.3f} 0.5 0.1 0.02 10 1.0")
        (d / "stats" / f"{hemi}.aparc.stats").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="examples/synthetic")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--rh-bug", action="store_true", help="write rh.aparc.stats files that declare '# hemi lh'")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    rows, man = [], []
    for i in range(a.n):
        sid = f"sub-S{i + 1:04d}"
        grp = rng.choice([0, 1, 2], p=[0.25, 0.45, 0.30])      # 0 unimpaired, 1 MCI, 2 dementia
        severity = max(0.0, [0.05, 0.5, 1.0][grp] + rng.normal(0, 0.2))
        write_recon(out / "recon" / sid, rng, severity, a.rh_bug)
        man.append({"subject_id": sid, "recon_dir": f"recon/{sid}"})
        cdr = [0.0, 0.5, 1.0][grp] if rng.random() > 0.08 else 0.0
        row = {"subject_id": sid, "age": round(rng.normal(72, 7), 1), "sex": int(rng.integers(0, 2)),
               "edu": int(rng.integers(0, 17)), "diagnosis_code": [1, 3, 4][grp], "target": grp,
               "CDR_global": cdr, "MMSE": int(np.clip(round(28 - 8 * severity + rng.normal(0, 2)), 0, 30)),
               "CDR_SB": round(max(0.0, 5 * severity + rng.normal(0, 0.8)), 1),
               "site": f"site{int(rng.integers(1, 4))}", "target_binary": int(grp > 0)}
        for dname in DOMAINS:
            row[f"{dname}_z"] = round(rng.normal(-1.6 * severity, 1.0), 2)
        if rng.random() < 0.05:
            row["Memory_z"] = np.nan                         # incomplete battery
        rows.append(row)
    pd.DataFrame(man).to_csv(out / "manifest.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "clinical.csv", index=False)
    print(f"wrote {a.n} synthetic subjects to {out}")


if __name__ == "__main__":
    main()
