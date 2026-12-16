#!/bin/bash
# Recompute rh.aparc.stats on the RIGHT hemisphere surfaces for one subject.
# Background: DeepPrep 25.1.0 (deepprep.nf, process anat_parcstats) calls mris_anatomical_stats for
# rh.aparc.stats with "lh white", so the file describes right-hemisphere labels on left-hemisphere
# geometry and declares "# hemi lh". The lh call is repeated unchanged as a fidelity check: its data
# rows should equal the original lh.aparc.stats.
#
# Run inside the same FreeSurfer/DeepPrep container that produced the reconstruction, with the
# reconstruction root mounted read-only and an output folder mounted at $OUT:
#   recompute_rh_aparc_stats.sh <SUBJECTS_DIR> <subject folder name> <subject_id> <OUT>
set -u
root=$1; subj=$2; sid=$3; out=$4
o=$out/$sid; mkdir -p "$o"; L=$root/$subj/label
export SUBJECTS_DIR=$root
cd /tmp
mris_anatomical_stats -th3 -mgz -cortex "$L/rh.cortex.label" -f "$o/rh.aparc.stats" -b -a "$L/rh.aparc.annot" -c "$L/aparc.annot.ctab" "$subj" rh white >"$o/rh.log" 2>&1; a=$?
mris_anatomical_stats -th3 -mgz -cortex "$L/lh.cortex.label" -f "$o/lh.aparc.stats" -b -a "$L/lh.aparc.annot" -c "$L/aparc.annot.ctab" "$subj" lh white >"$o/lh.log" 2>&1; b=$?
echo -e "$sid\t$a\t$b" >> "$out/status.tsv"
