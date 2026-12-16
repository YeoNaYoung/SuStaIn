# Order of execution

```
reconstruction folders (FreeSurfer / DeepPrep)            clinical table
        │                                                      │
        ▼                                                      ▼
 standardize: audit → volumes → peel → cortical          standardize: exclude
        │  subcortical_peel.csv, cortical.csv                  │  clinical_analysed.csv
        └──────────────────────────┬───────────────────────────┘
                                   ▼
        sustain: check → build → cv-parallel → main → validate
                                   │  input_zscored.csv, pickle_files/, results.json, pvd*.png
                                   ▼
                    posthoc (posthoc_NS<k>.json) → viz (figures/)
```

## What is decided where

| Decision | Place |
|---|---|
| Which subjects are read | manifest CSV |
| eTIV plausibility range, number of caudate peel passes | standardisation config |
| Row exclusions with counts | `exclusions` in the standardisation config |
| Complete-case filter, control definition, reclassification to control | `cohort_filter`, `labels` in the model config |
| Regions and how columns are combined | `features` |
| Covariates of the W-score | `normalization.covariates` |
| z thresholds, start points, MCMC length, folds, seed | `sustain` |
| Fold stratification | `stratify_by` |
| Reproducibility threshold | `validation.primary_endpoint` |
| Severity measures, cognitive domains, onset definition | `posthoc` |

## Subtype indices

pySuStaIn returns MCMC samples in sampler order and participant assignments in display order
(largest mixing fraction first). Read samples through `strucsustain.sustain.subtypes` so the two
are not mixed up.

## Not included

* Running the reconstruction itself (DeepPrep or FreeSurfer).
* Linking imaging identifiers to clinical records. That step uses hospital identifiers and stays
  outside this repository; its result is the manifest and the clinical table.
* Study-specific manuscript figures and tables.
