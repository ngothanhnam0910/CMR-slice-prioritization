#!/bin/bash
# ONE-SHOT official test: E3 x3 seeds + default nnUNet 2D (all fold 0) predict imagesTs once, then segeval metrics (names ftest_*, split test).
cd @NNUNET_DATA@
source env.sh
export PYTHONPATH=@CODE_DIR@:$PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
IN=raw/nnUNet_raw_data/Task027_ACDC/imagesTs; mkdir -p pred_f0test
run() { # name trainer plans
  echo "start predict $1 $(date)"
  nnUNet_predict -i $IN -o pred_f0test/$1 -t Task027_ACDC -m 2d -tr $2 -p $3 -f 0 -chk model_final_checkpoint > logs/ftest_predict_$1.log 2>&1
  echo "end predict $1 $(date) rc=$?"
}
T=nnUNetTrainerV2_MLflow_250epochs_SampleDice
run sd075mm $T nnUNetPlansv2.1_trgSp075mm
run sd075mm_rep2 ${T}_rep2 nnUNetPlansv2.1_trgSp075mm
run sd075mm_rep3 ${T}_rep3 nnUNetPlansv2.1_trgSp075mm
run default nnUNetTrainerV2_MLflow_250epochs nnUNetPlansv2.1
GT=raw/nnUNet_raw_data/Task027_ACDC
cd @CODE_DIR@
for n in sd075mm sd075mm_rep2 sd075mm_rep3 default; do
  PYTHONPATH=. python -m segeval metrics --pred @NNUNET_DATA@/pred_f0test/$n --gt @NNUNET_DATA@/$GT/labelsTs --images @NNUNET_DATA@/$GT/imagesTs \
    --name ftest_$n --split test --note "ONE-SHOT official test, fold-0 model $n" 2>&1 | tail -1 | sed "s/^/ftest_$n: /"
done
echo "TEST all done $(date)"
