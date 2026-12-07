#!/bin/bash
# E17-EXT inference only: fold-0 default 2D and 3D-fullres checkpoints (= def2d_s1, 3d_s1 of E16-TEST) on the converted M&Ms images.
# Step 0 verifies checkpoint identity on 2 ACDC test cases against the stored def2d_s1 / 3d_s1 softmax.
source @NNUNET_DATA@/env.sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
ND=@NNUNET_DATA@
IMG=$nnUNet_raw_data_base/nnUNet_raw_data/Task027_ACDC/imagesTs
MN=@MNMS1_DIR@/nnunet
CHK=$ND/pred_mnms/ident_check; mkdir -p $CHK/in
for c in patient101_frame01 patient120_frame01; do ln -sf $IMG/${c}_0000.nii.gz $CHK/in/; done
for cfg in 2d 3d_fullres; do
  tag=$([ $cfg = 2d ] && echo def2d_s1 || echo 3d_s1)
  echo "=== ident $cfg $(date)"
  nnUNet_predict -i $CHK/in -o $CHK/$tag -t Task027_ACDC -m $cfg -f 0 -tr nnUNetTrainerV2_MLflow_250epochs -chk model_final_checkpoint --save_npz \
      --num_threads_preprocessing 2 --num_threads_nifti_save 2
done
for cfg in 2d 3d_fullres; do
  tag=$([ $cfg = 2d ] && echo def2d_s1 || echo 3d_s1)
  echo "=== mnms $cfg $(date)"
  nnUNet_predict -i $MN/imagesTs -o $ND/pred_mnms/${tag}_npz -t Task027_ACDC -m $cfg -f 0 -tr nnUNetTrainerV2_MLflow_250epochs -chk model_final_checkpoint --save_npz \
      --num_threads_preprocessing 4 --num_threads_nifti_save 4
  echo "=== $cfg end $(date) rc=$?"
done
echo ALLDONE
