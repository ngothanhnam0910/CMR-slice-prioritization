# Biomarker-aware slice prioritization for reviewing cardiac MRI segmentations

Code for the paper *Biomarker-Aware Slice Prioritization for Reviewing Cardiac MRI Segmentations under a Review Budget*. It contains the review score (EF-Omit), the baselines, the oracle-correction simulation, the statistics and every table and figure of the paper, together with the nnU-Net v1 and MedNeXt extensions used to train the segmentation models and the log of pre-specified experiments.

No images, labels, predictions or model weights are included. All three datasets are public (see *Data*).

## Contents

| Folder | Content |
|---|---|
| `scripts/` | Data conversion, the review score and baselines (`review_budget24.py`, `review_budget7.py`, `sander_e47.py`), evaluation and statistics (`e52_summary.py` ... `e82.py`), figures (`fig_pipeline.py`, `fig_cases_e75.py`, `plot_embc_budget.py`), and the two drivers `run_e69.sh` (training on the official splits) and `run_e69_eval.sh` (evaluation). |
| `scripts/inference_as_run/` | The inference scripts used for the ACDC-trained models, kept as they were run (reference only; see *Predictions*). |
| `segeval/` | Dice / HD95 (`metrics.py`) and image IO, used by `e62.py`. |
| `nnunet_extensions/` | nnU-Net v1 trainer classes (250 epochs, per-slice Dice loss, repeat runs), the 0.75 mm 2D planner, and the MedNeXt trainer and 1 mm planner. |
| `docs/PREREGISTRATION_LOG.md` | Registration (before running) and outcome of every experiment E18-E82, including criteria that were missed. |
| `configure.py`, `paths.example.cfg` | Set the paths of your machine (below). |
| `env.sh` | nnU-Net v1 environment variables. |
| `requirements.txt` | Package versions used for all results. |

## Setup

1. Python 3.9 environment with the packages in `requirements.txt`. Install nnU-Net v1.7.0 from source (`pip install -e .` in a checkout of https://github.com/MIC-DKFZ/nnUNet, tag v1.7.0) and copy
   - `nnunet_extensions/trainers/*.py` to `nnunet/training/network_training/`,
   - `nnunet_extensions/planners/*.py` to `nnunet/experiment_planning/alternative_experiment_planning/target_spacing/`.
   For MedNeXt, install MedNeXt v1 (https://github.com/MIC-DKFZ/MedNeXt) and copy `nnunet_extensions/mednext/nnUNetTrainerV2_MedNeXt_MLflow.py` to `nnunet_mednext/training/network_training/MedNeXt/` and `experiment_planner_v21_isotropic1mm.py` to its `target_spacing/` planner folder.
2. Paths: every absolute path in the scripts is a placeholder such as `@OUT_DIR@`. Copy `paths.example.cfg` to `paths.cfg`, set your folders and run
   ```
   python configure.py paths.cfg
   ```
3. Run analysis scripts from the code folder with `OMP_NUM_THREADS=1 PYTHONPATH=. python scripts/<script>.py ...`. Tables are written to `@OUT_DIR@/qc/`.
4. Training logs go to MLflow (`MLFLOW_TRACKING_URI`, default `http://127.0.0.1:5000`; `run_e69.sh` uses a local file store).

## Data

| Dataset | Source | Expected location |
|---|---|---|
| ACDC | https://www.creatis.insa-lyon.fr/Challenge/acdc/ (training/ 100, testing/ 50 patients) | `@ACDC_DIR@` |
| M&Ms-1 | official release, https://www.ub.edu/mnms/ (Training/Labeled, Training/Unlabeled, Validation, Testing, `211230_MnMs_Dataset_information_diagnosis_opendataset.csv`) | `@MNMS1_DIR@/raw/MnM` |
| M&Ms-2 | official release of the M&Ms-2 challenge (Martín-Isla et al., IEEE JBHI 2023; access via the organisers at https://www.ub.edu/mnms/); `dataset/`, `dataset_information.csv`; subjects 1-160 training, 161-200 validation, 201-360 testing | `@MNMS2_DIR@/raw/MnM2` |

The labels are mapped to the ACDC convention (RV 1, myocardium 2, LV 3). The scripts expect the folder structure of the official releases.

## Pipeline

**1. Conversion**
```
python scripts/convert_acdc.py                 # Task027_ACDC, 5-fold split by patient (stratified by group)
python scripts/mnms_convert.py                 # M&Ms-1 -> nnU-Net layout + manifest.csv (vendor, diagnosis)
python scripts/mnms2_prep.py                   # M&Ms-2 -> nnU-Net layout + manifest.csv
python scripts/mnms2_orient.py prep|score      # M&Ms-2 orientation calibration for the ACDC-trained models
python scripts/mnms2_convert_B.py              # M&Ms-2 orientation candidate B (in-plane rotation by 270 degrees)
python scripts/make_mnms_tasks_official.py    # Task032_MnMs1Off, Task033_MnMs2Off on the official splits (+ test inputs)
#   then nnUNet_plan_and_preprocess -t 32 / -t 33, then:
python scripts/make_mnms_tasks_official.py --write_splits   # fold 0 = official training / official validation
python scripts/e52_gt_protocol.py              # labelled slices per dataset (annotation protocol check)
```

**2. Training** (all: 250 epochs, final checkpoint)

| Model | Command (after `source env.sh`; `nnUNet_plan_and_preprocess -t <id>` first) |
|---|---|
| A1, A2: nnU-Net 2D / 3D full-res on ACDC | `nnUNet_train 2d\|3d_fullres nnUNetTrainerV2_MLflow_250epochs Task027_ACDC <fold> --npz` (fold 0 for evaluation; folds 0-4 for the development pool) |
| S1-S3: 2D nnU-Net, 0.75 mm, per-slice Dice | plans: `nnUNet_plan_and_preprocess -t 27 -pl3d None -pl2d ExperimentPlanner2D_v21_trgSp075mm`; train: `nnUNet_train 2d nnUNetTrainerV2_MLflow_250epochs_SampleDice[_rep2\|_rep3] Task027_ACDC 0 --npz -p nnUNetPlansv2.1_trgSp075mm` |
| MX: MedNeXt-B kernel 3 | MedNeXt v1, trainer `nnUNetTrainerV2_MedNeXt_B_kernel3_250ep`, plans `nnUNetPlansv2.1_trgSp_1x1x1` (planner `ExperimentPlanner3D_v21_customTargetSpacing_1x1x1`), fold 0 |
| N2, N3 (+ repeat runs): target-trained | `bash scripts/run_e69.sh 32\|33 2d\|3d_fullres [rep2\|rep3]` (trains on the official training split, validates on the official validation split, predicts the official test split once) |

**3. Predictions** (softmax `.npz`, fold 0, `model_final_checkpoint`; nnU-Net with its default mirroring, MedNeXt with `--disable_tta`). `scripts/review_budget24.py` (function `cfg`) lists the folder each model is read from:

| Evaluation mode | Group | Input images | Models |
|---|---|---|---|
| `test`, `mxT` | G1 | ACDC `imagesTs` | A1, A2, S1; MX |
| `m1`, `mxF1` | G2 | M&Ms-1 all labelled subjects | A1, A2, S1-S3; MX |
| `m2A`, `m2B`, `mxA`, `mxB` | G3 | M&Ms-2 all subjects, orientation A and B | A1, A2, S1-S3; MX |
| `e52m1`, `e52m2` | G4, G5 | official test splits | N2 (2D), N3 (3D) |
| `e61m1`, `e61m2` | repeat runs | official test splits | N2 rep2, N2 rep3 |
| `fit` / `dev` | development pool | ACDC training, out-of-fold `validation_raw` of A1, A2 (5 folds) | |

`scripts/inference_as_run/` holds the scripts that produced these folders.

**4. Development pool** (fitted once, never refitted on evaluation data)
```
python scripts/review_budget7.py dev          # omission constants rho_1, rho_2 -> qc/review_budget7_rho.json
python scripts/review_budget24.py fit         # Ruckli-style logistic model
python scripts/sander_e47.py train            # Sander-style failure detector
python scripts/e48_ruckli_dev.py; python scripts/e48_sander_dev.py   # tuning of both adaptations
```

**5. Evaluation.** For each evaluation mode run the per-mode block of `run_e69_eval.sh` (`review_budget24.py <mode>`, `sander_e47.py apply <mode>`, `review_budget25.py`, `review_budget26.py`, `review_budget27.py`), then the summaries. `bash scripts/run_e69_eval.sh` does this for the target-trained groups and recomputes every summary table.

## Paper items

| Paper item | Script | Output in `@OUT_DIR@/qc/` |
|---|---|---|
| Table I (Dice, RV EF error before review) | `e62.py compute`, `e62.py report`; `e59.py` | `e62.txt`, `e59.txt` |
| Table II (k = 1, k = 3, share > 5 points), Holm over 15 comparisons, components (ablation) | `e59.py` | `e59.txt`, `e59_rows.csv` |
| Fig. 3 (error against budget) | `fig_budget_curves.py`, `plot_embc_budget.py` | `fig_budget_rows.csv`, figure |
| Basal-first at k = 3 (Holm), Dice tertiles with basal-first | `e68bcd.py` | `e68bcd.txt` |
| Basal-first at k = 1 and on the share > 5 points (post hoc) | `e70.py` | `e70.txt` |
| Omission subgroup | `e53_55.py` | `e53_55.txt` |
| Dice tertiles | `e63.py` | `e63.txt` |
| Review-induced increases | `e65.py` | `e65.txt` |
| Vendor and diagnosis subgroups | `e67.py` | `e67.txt` |
| EDV / ESV after review | `e62.py report`, `e59.py` | `e62.txt`, `e59.txt` |
| Ablation table and separate sensitivity of rho_1, rho_2 | `e71.py` | `e71.txt`, `e71_rows.csv` |
| EF-Omit versus basal-first by stratum (post hoc) | `e72.py` | `e72.txt`, `e72_rows.csv` |
| Orders computed on the predicted slice range | `e73.py` | `e73.txt`, `e73_rows.csv` |
| Share of evaluations with an omitted RV slice that each order reviews | `e74b_omit_hits.py` | printed |
| Fig. 2, qualitative cases (`fig_cases75_ieee.pdf`, `fig_cases75_arxiv.pdf`; the earlier selection E74: `fig_cases.py`) | `fig_cases_e75.py` | `e75.txt`, figure in `@PAPER_DIR@/figures/` |
| Three-run ensembles and disagreement (MI, STD) | `e76_build.py` (needs the predictions of the repeat runs), then `e76.py` | `e76.txt`, `e76_rows.csv` |
| Adaptive stopping (Discussion) | `e77.py` | `e77.txt`, `e77_rows.csv` |
| Fixed ES:ED ratio sweep vs patient-specific derivative (Appendix) | `e78.py` | `e78.txt`, `e78_rows.csv` |
| Omitted slices on G1 (E79) and argmax vs 0.5 threshold in Eq. 1 (E80) | `e79_80.py` | `e79_80.txt`, `e79_80_rows.csv` |
| Relative gain by budget and large-error thresholds (E81, Appendix) | `e81.py` (reads `fig_budget_rows.csv`) | `e81.txt` |
| Calibration of the RV softmax and agreement of u_s with the misclassified area (Method) | `e82.py` | `e82.txt`, `e82_slices.csv` |
| Fig. 1, pipeline | `fig_pipeline.py` | `fig_pipeline.pdf` in the given output folder |
| LV EF | `e59.py` with `RB24_CLS=3` (E60) | `e59.txt` |

The analysis scripts were checked after packaging: configured with the original paths, every file matches the version that produced the paper apart from comments and docstrings, the absolute paths of `scripts/inference_as_run/run_test_oneshot.sh`, and the subject-information csv read by `mnms_convert.py` and `mnms2_prep.py`, which is now taken from the release folder (same content as the copy used originally); and `e59.py`, `e70.py` and `plot_embc_budget.py` run from the package reproduce the paper's tables and figure.

## Licence

Apache License 2.0 (see `LICENSE`), the licence of nnU-Net and MedNeXt on which the training code builds. `nnunet_extensions/mednext/experiment_planner_v21_isotropic1mm.py` is an unmodified copy from MedNeXt and keeps its original copyright header. The datasets are not covered by this licence; their own terms of use apply.
