#!/bin/bash
# E21 inference only: 5 frozen fold-0 models on M&Ms-2 variant $1 (A raw | B rot270)
V=$1
source @NNUNET_DATA@/env.sh
export PYTHONPATH=@CODE_DIR@:$PYTHONPATH OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
ND=@NNUNET_DATA@
IN=@MNMS2_DIR@/$([ $V = A ] && echo nnunet || echo nnunet_B)/imagesTs
O=$ND/pred_mnms2
P="--save_npz --num_threads_preprocessing 3 --num_threads_nifti_save 3"
echo "=== $V A1 $(date)"; nnUNet_predict -i $IN -o $O/${V}_def2d_s1_npz -t Task027_ACDC -m 2d -tr nnUNetTrainerV2_MLflow_250epochs -f 0 -chk model_final_checkpoint $P
echo "=== $V A2 $(date)"; nnUNet_predict -i $IN -o $O/${V}_3d_s1_npz -t Task027_ACDC -m 3d_fullres -tr nnUNetTrainerV2_MLflow_250epochs -f 0 -chk model_final_checkpoint $P
for pair in "S1:nnUNetTrainerV2_MLflow_250epochs_SampleDice" "S2:nnUNetTrainerV2_MLflow_250epochs_SampleDice_rep2" "S3:nnUNetTrainerV2_MLflow_250epochs_SampleDice_rep3"; do
  tag=${pair%%:*}; tr=${pair#*:}
  echo "=== $V $tag $(date)"; nnUNet_predict -i $IN -o $O/${V}_${tag}_npz -t Task027_ACDC -m 2d -tr $tr -p nnUNetPlansv2.1_trgSp075mm -f 0 -chk model_final_checkpoint $P
done
echo ALLDONE
