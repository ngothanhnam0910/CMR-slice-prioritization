#!/bin/bash
# E27: MedNeXt-B fold 0 (final ckpt, no TTA) on the full M&Ms-2, variants A and B; reuses the E26 subset predictions (copied, then skipped by nnU-Net).
source @MEDNEXT_DATA@/env.sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
P=@NNUNET_DATA@/pred_mnx
for v in A B; do
  src=@MNMS2_DIR@/$([ $v = A ] && echo nnunet || echo nnunet_B)
  O=$P/m2${v}_full_npz; mkdir -p $O; cp -n $P/m2${v}_npz/* $O/
  echo "=== $v $(date) existing $(ls $O | grep -c npz)"
  mednextv1_predict -i $src/imagesTs -o $O -t Task027_ACDC -m 3d_fullres -f 0 -tr nnUNetTrainerV2_MedNeXt_B_kernel3_250ep -p nnUNetPlansv2.1_trgSp_1x1x1 \
     -chk model_final_checkpoint --save_npz --disable_tta --num_threads_preprocessing 2 --num_threads_nifti_save 2
  echo "=== $v end $(date) n=$(ls $O | grep -c npz)"; touch $O/.done
done
cd @CODE_DIR@
for m in mnxF2A mnxF2B; do OMP_NUM_THREADS=1 PYTHONPATH=. python scripts/review_budget9.py $m > @OUT_DIR@/mnx/logs/rb9_$m.log 2>&1; echo "analysis $m rc=$?"; done
echo ALL_E27_DONE
