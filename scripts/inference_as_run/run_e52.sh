#!/bin/bash
# E52: train nnU-Net v1 2D + 3D on M&Ms-1 (Task030) and M&Ms-2 (Task031), single split ("fold 0"), 250 epochs,
# then predict the held-out test patients once (TTA, softmax npz), same settings as the ACDC-trained A1/A2.
# usage: run_e52.sh <task_id 30|31> <2d|3d_fullres>
source @NNUNET_DATA@/env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export nnUNet_n_proc_DA=6
export MLFLOW_TRACKING_URI=file://@NNUNET_DATA@/mlruns_E52 MLFLOW_EXPERIMENT_NAME=E52-train-on-target
tid=$1; cfg=$2
task=$( [ "$tid" = 30 ] && echo Task030_MnMs1 || echo Task031_MnMs2 )
tag=$( [ "$tid" = 30 ] && echo m1 || echo m2 )
TR=nnUNetTrainerV2_MLflow_250epochs
ND=@NNUNET_DATA@
echo "=== train $task $cfg start $(date)"
nnUNet_train $cfg $TR $task 0 --npz ${RESUME:+-c}
echo "=== train end $(date) rc=$?"
out=$ND/pred_E52/${tag}_${cfg}_npz
mkdir -p $out
echo "=== predict test start $(date)"
nnUNet_predict -i $ND/E52_input/${tag}_test -o $out -t $tid -m $cfg -f 0 -tr $TR -z -chk model_final_checkpoint
echo "=== predict end $(date) rc=$?"
touch $out/.done
