# SuStaIn: structural MRI subtype and stage analysis

Code for a structural-MRI subtype and stage analysis with z-score SuStaIn
(Young et al., *Nat Commun* 2018;9:4273). It covers four steps, each with its own entry point:

| Step | Module | What it does | Entry point |
|---|---|---|---|
| 1 | `strucsustain.standardize` | FreeSurfer/DeepPrep reconstruction folders → analysis tables | `strucsustain-standardize` |
| 2 | `strucsustain.sustain` | W-scores, cross-validation, main fit, validation | `strucsustain` |
| 3 | `strucsustain.posthoc` | bootstrap confidence intervals, effect sizes, onset stages | `strucsustain-posthoc` |
| 4 | `strucsustain.viz` | figures from the files steps 2 and 3 write | `strucsustain-viz` |

This is not the SuStaIn algorithm itself. Model fitting uses the authors' package,
[pySuStaIn](https://github.com/ucl-pond/pySuStaIn). The Python package here is named `strucsustain`.

**This repository holds code only.** It contains no participant data, no identifiers and no result
tables. `examples/make_synthetic_data.py` writes random data so that every step can be tried.

## Quick start (synthetic data)

```bash
pip install -e ".[dev]"
# model fitting also needs pySuStaIn (not on PyPI); see "Dependencies"
python examples/make_synthetic_data.py --out examples/synthetic --n 150
strucsustain-standardize --config configs/standardize.example.json --stage all
strucsustain --config configs/model.example.json --stage check
strucsustain --config configs/model.example.json --stage build
strucsustain --config configs/model.example.json --stage cv-parallel --fast
strucsustain --config configs/model.example.json --stage main --fast
strucsustain --config configs/model.example.json --stage validate --fast
strucsustain-posthoc --config configs/model.example.json --n-subtypes 2 --boot 200
strucsustain-viz --config configs/model.example.json --n-subtypes 2
pytest
```

`--fast` uses the short settings in `sustain.fast` of the config. Drop it for a real run.

## Using your own data

Copy the two files in `configs/` to `configs/<name>.local.json` (ignored by git) and edit them.
Nothing in the code names a path, a site or a column of a particular study.

### Step 1 inputs

| File | Columns |
|---|---|
| manifest CSV | `subject_id`, `recon_dir` (folder with `mri/aseg.mgz`, `mri/transforms/talairach.xfm`, `stats/brainvol.stats`, `stats/{lh,rh}.aparc.stats`) |
| clinical CSV | `subject_id` and whatever the exclusion rules and the model config refer to (age, sex, education, diagnosis, severity scales, cognitive domain scores, site) |

### Step 1 stages and outputs

| Stage | Output | Notes |
|---|---|---|
| `audit` | `rh_aparc_audit.json` | counts the hemisphere declared in each `rh.aparc.stats` header |
| `volumes` | `subcortical.csv` | 22 aseg label volumes (voxel count × voxel volume), `brainvol.stats` measures, eTIV = 1948106 / \|det(talairach)\|; eTIV outside `etiv_range_mm3` is set to missing |
| `peel` | `subcortical_peel.csv` | caudate voxels 6-connected to ventricle, choroid plexus, CSF, background or white-matter hypointensity are removed; `n_pass` 2 repeats it once |
| `cortical` | `cortical.csv` | `{lh,rh}_<region>_{GrayVol,ThickAvg}` for the Desikan–Killiany atlas |
| `exclude` | `clinical_analysed.csv`, `exclusion_log.json` | rows matching every condition of an `exclusions` rule are removed; the log gives counts per rule |

**Right-hemisphere check.** DeepPrep 25.1.0 writes `rh.aparc.stats` from the left white surface
(the file then declares `# hemi lh`). The `cortical` stage stops when it meets such a file. Recompute
the right hemisphere with `scripts/recompute_rh_aparc_stats.sh` inside the same container and set
`rh_stats_dir` in the config.

### Step 2 stages

`check` → `build` → `cv` or `cv-parallel` → `main` → `validate`. The model config sets the tables,
the complete-case filter, the control definition, the regions (`features`), the covariates of the
W-score, the z thresholds, the number of start points, MCMC iterations, folds, the seed and the
stratification columns. `src/strucsustain/sustain/schema.json` describes every key.

The W-score of a region is the residual of a linear regression on the covariates fitted in the control
group, divided by the standard deviation of the control residuals, with the sign set so that atrophy is
positive.

Outputs in the fit folder: `input_zscored.csv`, `input_meta.json`, `pickle_files/`, `cv_result.json`,
`subject_assignments.csv`, `main_samples.npz`, `results.json`, `report.md`, `pvd*.png`.

### Steps 3 and 4

`strucsustain-posthoc` reads the `posthoc` block of the model config and writes
`posthoc_NS<k>.json` (aggregate values only): Spearman correlation of stage with each severity
measure, Cliff's delta of stage between diagnostic groups, and the onset stage of each cognitive
domain within each subtype, all with percentile-bootstrap 95% intervals. The intervals resample
participants with subtype and stage held fixed; they do not include the uncertainty of the model fit.

`strucsustain-viz` writes `figures/stage_by_group_NS<k>.png`, `figures/model_order.png` and
`figures/onset_stages_NS<k>.png`. Positional variance diagrams come from the `validate` stage.

## Dependencies

Python ≥ 3.10. Versions of the analysis environment are in `requirements.txt`.
pySuStaIn is installed from source; the analysis used commit `708fa22d89c9692dbeafcc2c31a1c8460ced5640`:

```bash
pip install "pySuStaIn @ git+https://github.com/ucl-pond/pySuStaIn@708fa22d89c9692dbeafcc2c31a1c8460ced5640"
```

Its dependency `awkde` needs a C++ compiler. Step 1 needs neither pySuStaIn nor FreeSurfer, only the
files a reconstruction has already written. Recomputing right-hemisphere statistics needs FreeSurfer
(`mris_anatomical_stats`).

## Layout

```
src/strucsustain/
  standardize/   freesurfer.py  caudate_peel.py  rh_aparc.py  cohort.py  cli.py
  sustain/       config.py  data.py  model.py  fit.py  subtypes.py  validate.py  check.py  schema.json
  posthoc/       assignments.py  stats.py  cli.py
  viz/           figures.py  cli.py
  cli.py
configs/         standardize.example.json  model.example.json
examples/        make_synthetic_data.py
scripts/         recompute_rh_aparc_stats.sh
tests/
docs/            PIPELINE.md  DATA_CHECKLIST.md
```

## Data and privacy

Do not commit data. `.gitignore` blocks tables, images, fit outputs and `*.local.json` configs.
Read `docs/DATA_CHECKLIST.md` before pushing a change.

## Licence and citation

MIT licence, see `LICENSE`. One function is adapted from pySuStaIn, see `THIRD_PARTY_NOTICES.md`.
Citation: to be added when the article is published.
