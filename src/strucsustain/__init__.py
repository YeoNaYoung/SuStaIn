"""strucsustain: structural-MRI standardisation, SuStaIn fitting, post hoc statistics and figures.

Sub-packages
    standardize  FreeSurfer/DeepPrep outputs -> analysis tables (regional volumes, eTIV,
                 caudate boundary correction, right-hemisphere aparc correction, row exclusions)
    sustain      config-driven z-score SuStaIn: W-score input, cross-validation, main fit, validation
    posthoc      bootstrap confidence intervals, Cliff's delta, kernel onset stages, Holm correction
    viz          figures drawn from the files the other stages write
"""
__version__ = "0.1.0"
