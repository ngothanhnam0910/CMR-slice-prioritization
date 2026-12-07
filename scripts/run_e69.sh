#!/bin/bash
# E69: train nnU-Net v1 on the ORGANISERS' split (Task032 M&Ms-1, Task033 M&Ms-2), fold 0 = official train / official val, 250 epochs,
# then predict the official test subjects ONCE (final checkpoint, default mirroring TTA, softmax npz). Same settings as E52/E61.
# usage: run_e69.sh <32|33> <2d|3d_fullres> [rep2|rep3]
source @NNUNET_DATA@/env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export nnUNet_n_proc_DA=${NPROC_DA:-6} PYTHONPATH=@CODE_DIR@${PYTHONPATH:+:$PYTHONPATH}
export MLFLOW_TRACKING_URI=file://@NNUNET_DATA@/mlruns_E52 MLFLOW_EXPERIMENT_NAME=E69-official-split
tid=$1; cfg=$2; rep=$3
# one instance per configuration (a duplicated launch on 2026-11-28 ran two trainers into the same folder)
exec 9>@NNUNET_DATA@/logs/.e69_${tid}_${cfg}${rep:+_$rep}.lock; flock -n 9 || { echo "already running: $tid $cfg $rep"; exit 1; }
task=$( [ "$tid" = 32 ] && echo Task032_MnMs1Off || echo Task033_MnMs2Off )
tag=$( [ "$tid" = 32 ] && echo m1 || echo m2 )
TR=nnUNetTrainerV2_MLflow_250epochs${rep:+_$rep}
ND=@NNUNET_DATA@
echo "=== train $task $cfg $TR start $(date)"
nnUNet_train $cfg $TR $task 0 --npz ${RESUME:+-c}
rc=$?; echo "=== train end $(date) rc=$rc"; [ $rc -ne 0 ] && exit $rc
out=$ND/pred_E69/${tag}_${cfg}${rep:+_$rep}_npz
mkdir -p $out
echo "=== predict official test start $(date)"
nnUNet_predict -i $ND/E69_input/${tag}_test -o $out -t $tid -m $cfg -f 0 -tr $TR -z -chk model_final_checkpoint
rc=$?; echo "=== predict end $(date) rc=$rc"; [ $rc -eq 0 ] && touch $out/.done
