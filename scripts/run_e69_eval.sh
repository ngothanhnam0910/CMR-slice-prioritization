#!/bin/bash
# E69 evaluation (docs/PREREGISTRATION_LOG.md 'E69'): re-run every analysis with the official-split target-trained predictions (pred_E69).
# Phase A (after the 4 main models predicted the official test): E52-type cells e52m1/e52m2 and every G1-G5 analysis that does not need G6/G7.
# Phase B (after the 4 repeat runs): E61 cells, E62 segmentation (incl. whole-volume Dice), and the analyses that read e62/e61 outputs.
# Rules, constants, Ruckli logistic and Sander detectors are frozen; nothing is refitted.
set -x
ND=@NNUNET_DATA@; cd @CODE_DIR@
PY=@NNUNET_REPO@/.venv/bin/python
export OMP_NUM_THREADS=1 PYTHONPATH=. TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
for t in m1 m2; do for c in 2d 3d_fullres; do until [ -f $ND/pred_E69/${t}_${c}_npz/.done ]; do sleep 300; done; done; done
echo PHASE_A_START $(date)
for t in m1 m2; do
  M=e52$t
  $PY scripts/review_budget24.py $M
  RB24_DIL=1 RB24_TAG=_e48 $PY scripts/review_budget24.py $M
  ROTS="0"; [ "$t" = m2 ] && ROTS="0 1"
  for r in $ROTS; do
    SANDER_ROT=$r $PY scripts/sander_e47.py apply $M
    SANDER_ROT=$r SANDER_TAG=_e48box $PY scripts/sander_e47.py apply $M
    SANDER_ROT=$r $PY scripts/review_budget25.py $M
    SANDER_ROT=$r SANDER_TAG=_e48box $PY scripts/review_budget25.py $M
  done
  $PY scripts/review_budget26.py $M
  $PY scripts/review_budget27.py $M
done
$PY scripts/e52_summary.py
$PY scripts/e53_55.py
$PY scripts/e56_failures.py
$PY scripts/e57.py
$PY scripts/e58_imperfect.py
$PY scripts/e59.py
RB24_CLS=3 $PY scripts/e59.py
$PY scripts/e64bd.py
$PY scripts/e65.py
$PY scripts/e66.py
$PY scripts/e67.py
$PY scripts/e68a.py
$PY scripts/e68bcd.py
$PY scripts/fig_budget_curves.py
echo PHASE_A_DONE $(date)
for t in m1 m2; do for r in rep2 rep3; do until [ -f $ND/pred_E69/${t}_2d_${r}_npz/.done ]; do sleep 300; done; done; done
echo PHASE_B_START $(date)
for t in m1 m2; do $PY scripts/sander_e47.py apply e61$t; done
E59_MODES=e61m1,e61m2 E59_OUT=e61 $PY scripts/e59.py
$PY scripts/e62.py compute
$PY scripts/e62.py report
$PY scripts/e63.py
$PY scripts/e68bcd.py
echo PHASE_B_DONE $(date)
