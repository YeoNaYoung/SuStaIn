import numpy as np
import pandas as pd

from strucsustain.standardize import caudate_peel, cohort, freesurfer


def test_etiv_identity_transform(tmp_path):
    p = tmp_path / "talairach.xfm"
    p.write_text("Linear_Transform =\n1 0 0 0\n0 1 0 0\n0 0 1 0;\n")
    assert abs(freesurfer.etiv_from_talairach(p) - freesurfer.ETIV_SCALE_MM3) < 1e-6


def test_etiv_missing_file_is_nan(tmp_path):
    assert np.isnan(freesurfer.etiv_from_talairach(tmp_path / "none.xfm"))


def _seg():
    seg = np.full((20, 20, 20), 2, dtype=np.int16)      # white matter
    seg[8:12, 8:12, 8:12] = 11                          # 4x4x4 left caudate
    seg[7, 8:12, 8:12] = 4                              # lateral ventricle on one face
    return seg


def test_peel_removes_only_the_ventricular_face():
    assert caudate_peel.peeled_caudate_voxels(_seg(), "Left-Caudate", n_pass=1) == 64 - 16


def test_second_pass_removes_the_next_layer():
    assert caudate_peel.peeled_caudate_voxels(_seg(), "Left-Caudate", n_pass=2) == 64 - 32


def test_white_matter_boundary_is_kept():
    seg = np.full((20, 20, 20), 2, dtype=np.int16)
    seg[8:12, 8:12, 8:12] = 11
    assert caudate_peel.peeled_caudate_voxels(seg, "Left-Caudate", n_pass=2) == 64


def test_exclusion_needs_every_condition():
    df = pd.DataFrame({"subject_id": list("abcd"), "diagnosis_code": [3, 3, 1, 4], "CDR_global": [0, 0.5, 0, 1]})
    rules = [{"name": "MCI record with CDR 0",
              "all": [{"column": "diagnosis_code", "equals": 3}, {"column": "CDR_global", "equals": 0}]}]
    kept, log = cohort.apply_exclusions(df, rules)
    assert kept["subject_id"].tolist() == ["b", "c", "d"]
    assert log[-1] == {"step": "MCI record with CDR 0", "n": 3, "removed": 1}
