#!/bin/bash
# E38: MedNeXt-B k3 250ep fold 0 (final ckpt, no TTA, softmax saved) on the rest of M&Ms-1 and on the ACDC test images.
source @MEDNEXT_DATA@/env.sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
P=@NNUNET_DATA@/pred_mnx
RUN="mednextv1_predict -t Task027_ACDC -m 3d_fullres -f 0 -tr nnUNetTrainerV2_MedNeXt_B_kernel3_250ep -p nnUNetPlansv2.1_trgSp_1x1x1 -chk model_final_checkpoint --save_npz --disable_tta --num_threads_preprocessing 2 --num_threads_nifti_save 2"
O=$P/m1_full_npz; mkdir -p $O; cp -n $P/m1_npz/* $O/
echo "=== m1_full $(date) existing $(ls $O | grep -c npz)"
$RUN -i @MNMS1_DIR@/nnunet/imagesTs -o $O
echo "=== m1_full end $(date) n=$(ls $O | grep -c npz)"; touch $O/.done
O=$P/test_npz; mkdir -p $O
echo "=== test $(date)"
$RUN -i @NNUNET_DATA@/raw/nnUNet_raw_data/Task027_ACDC/imagesTs -o $O
echo "=== test end $(date) n=$(ls $O | grep -c npz)"; touch $O/.done
echo ALL_E38_INFER_DONE
