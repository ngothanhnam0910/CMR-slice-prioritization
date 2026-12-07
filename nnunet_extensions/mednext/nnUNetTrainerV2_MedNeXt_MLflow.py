"""MedNeXt trainers with a shorter schedule, early stopping and MLflow logging.

- max_num_epochs = 250 (poly LR decays to 0 over 250 epochs; 1 epoch = 250 iterations as in nnU-Net)
- early stopping on the EMA of the online validation Dice (nnU-Net's val_eval_criterion_MA, alpha 0.9):
  stop when it has not improved by > ES_MIN_DELTA for ES_PATIENCE epochs, but never before ES_MIN_EPOCHS.
  The validation fold of the CV split is used for this; the ACDC test set is never touched.
- after training the best-EMA checkpoint (model_best.model) is loaded, so the post-training validation and
  final_* metrics are those of the selected model. model_final_checkpoint.model is the last epoch.
- MLflow: MLFLOW_TRACKING_URI (default http://127.0.0.1:5000), MLFLOW_EXPERIMENT_NAME (default nnUNet-ACDC).
  One run per (trainer, fold); run id kept in <fold dir>/mlflow_run_id.txt. MLflow errors never stop training.
"""
import json
import os
from contextlib import contextmanager

import numpy as np
from batchgenerators.utilities.file_and_folder_operations import isfile, join, load_json

from nnunet_mednext.training.network_training.MedNeXt.nnUNetTrainerV2_MedNeXt import (
    nnUNetTrainerV2_MedNeXt_S_kernel3, nnUNetTrainerV2_MedNeXt_B_kernel3, nnUNetTrainerV2_MedNeXt_M_kernel3,
    nnUNetTrainerV2_MedNeXt_L_kernel3, nnUNetTrainerV2_MedNeXt_B_kernel5, nnUNetTrainerV2_MedNeXt_L_kernel5)

# fg class names for the ACDC Task027 label map (1 RV, 2 MLV, 3 LVC)
CLASS_NAMES = {1: "RV", 2: "Myo", 3: "LV"}


class MLflowEarlyStoppingMixin:
    MAX_EPOCHS = 250
    ES_PATIENCE = 30
    ES_MIN_DELTA = 5e-4
    ES_MIN_EPOCHS = 50
    ES_ENABLED = True          # False: always train MAX_EPOCHS (the *_250ep trainers), es_* metrics stay informational
    LOAD_BEST_AFTER = True     # False: validate the last-epoch model, like nnU-Net does (model_final_checkpoint.model)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_num_epochs = self.MAX_EPOCHS
        self.es_best = None
        self.es_best_epoch = None
        self.es_stopped_epoch = None
        self._mlflow = None

    # ---------------- early stopping ----------------
    def _es_file(self):
        return join(self.output_folder, "early_stopping.json")

    def on_epoch_end(self):
        continue_training = super().on_epoch_end()  # nnUNetTrainerV2: epoch < max_num_epochs
        ma = float(self.val_eval_criterion_MA)
        if self.es_best is None or ma > self.es_best + self.ES_MIN_DELTA:
            self.es_best, self.es_best_epoch = ma, self.epoch
        elif self.ES_ENABLED and self.epoch + 1 >= self.ES_MIN_EPOCHS and self.epoch - self.es_best_epoch >= self.ES_PATIENCE:
            self.print_to_log_file("Early stopping at epoch %d: val Dice EMA has not improved by > %g since epoch %d "
                                   "(best EMA %.4f)" % (self.epoch, self.ES_MIN_DELTA, self.es_best_epoch, self.es_best))
            self.es_stopped_epoch = self.epoch
            continue_training = False
        with open(self._es_file(), "w") as f:
            json.dump({"es_best": self.es_best, "es_best_epoch": self.es_best_epoch,
                       "es_stopped_epoch": self.es_stopped_epoch}, f)
        if self._mlflow is not None:
            try:
                self._mlflow.log_metrics({"val_dice_ema": ma, "es_epochs_since_best": self.epoch - self.es_best_epoch},
                                         step=self.epoch)
            except Exception as e:
                print("MLflow log failed (%s: %s)" % (type(e).__name__, e))
        return continue_training

    # ---------------- MLflow ----------------
    @contextmanager
    def _mlflow_run(self):
        try:
            import mlflow
            mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
            mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT_NAME", "nnUNet-ACDC"))
            id_file = join(self.output_folder, "mlflow_run_id.txt")
            run_id = open(id_file).read().strip() if isfile(id_file) else None
            name = "%s-fold%s" % (self.__class__.__name__.replace("nnUNetTrainerV2_", ""), self.fold)
            run = mlflow.start_run(run_id=run_id) if run_id else mlflow.start_run(run_name=name)
            if not run_id:
                open(id_file, "w").write(run.info.run_id)
                self._mlflow_log_params(mlflow)
        except Exception as e:
            print("MLflow disabled (%s: %s)" % (type(e).__name__, e))
            yield None
            return
        try:
            yield mlflow
        finally:
            try:
                mlflow.end_run()
            except Exception:
                pass

    def _mlflow_log_params(self, mlflow):
        stage = self.plans['plans_per_stage'][self.stage]
        mlflow.set_tags({"model": "MedNeXt-v1", "config": "3d_fullres", "trainer": self.__class__.__name__,
                         "task": self.plans.get("dataset_name", ""), "split": "patient-level, stratified by group",
                         "plans": "nnUNetPlansv2.1_trgSp_1x1x1"})
        mlflow.log_params({
            "fold": self.fold, "max_num_epochs": self.max_num_epochs, "initial_lr": self.initial_lr,
            "optimizer": type(self.optimizer).__name__,
            "batch_size": stage["batch_size"], "patch_size": str(list(stage["patch_size"])),
            "spacing": str(list(np.round(stage["current_spacing"], 4))),
            "n_train": len(self.dataset_tr), "n_val": len(self.dataset_val),
            "weight_decay": self.weight_decay, "fp16": self.fp16,
            "n_params_M": round(sum(p.numel() for p in self.network.parameters()) / 1e6, 2),
            "es_enabled": self.ES_ENABLED, "load_best_after": self.LOAD_BEST_AFTER, "es_patience": self.ES_PATIENCE, "es_min_delta": self.ES_MIN_DELTA, "es_min_epochs": self.ES_MIN_EPOCHS,
        })

    def run_training(self):
        if isfile(self._es_file()):  # resumed with -c
            s = load_json(self._es_file())
            self.es_best, self.es_best_epoch = s["es_best"], s["es_best_epoch"]
        with self._mlflow_run() as mlflow:
            self._mlflow = mlflow
            try:
                ret = super().run_training()
            finally:
                self._mlflow = None
            try:
                if mlflow is not None:
                    mlflow.log_metrics({"es_best_epoch": float(self.es_best_epoch), "es_best_val_dice_ema": self.es_best,
                                        "epochs_trained": float(self.epoch + 1)})
                    p = join(self.output_folder, "progress.png")
                    if isfile(p):
                        mlflow.log_artifact(p)
            except Exception:
                pass
        # validate / report the selected (best val-EMA) model, not the last epoch (unless LOAD_BEST_AFTER is False)
        if self.LOAD_BEST_AFTER and isfile(join(self.output_folder, "model_best.model")):
            self.print_to_log_file("loading model_best.model for the post-training validation")
            self.load_best_checkpoint(train=False)
        return ret

    def finish_online_evaluation(self):
        per_class = None
        try:
            tp, fp, fn = (np.sum(x, 0) for x in (self.online_eval_tp, self.online_eval_fp, self.online_eval_fn))
            per_class = 2 * tp / (2 * tp + fp + fn + 1e-8)
        except Exception:
            pass
        super().finish_online_evaluation()
        if self._mlflow is None:
            return
        try:
            m = {"train_loss": self.all_tr_losses[-1], "val_loss": self.all_val_losses[-1],
                 "val_dice_mean": self.all_val_eval_metrics[-1], "lr": self.optimizer.param_groups[0]["lr"]}
            if per_class is not None:
                for i, d in enumerate(per_class, start=1):
                    m["val_dice_%s" % CLASS_NAMES.get(i, "c%d" % i)] = float(d)
            self._mlflow.log_metrics({k: float(v) for k, v in m.items()}, step=self.epoch)
        except Exception as e:
            print("MLflow log failed (%s: %s)" % (type(e).__name__, e))

    def validate(self, *args, **kwargs):
        ret = super().validate(*args, **kwargs)
        summary = join(self.output_folder, kwargs.get("validation_folder_name", "validation_raw"), "summary.json")
        if isfile(summary):
            with self._mlflow_run() as mlflow:
                if mlflow is not None:
                    try:
                        mean = load_json(summary)["results"]["mean"]
                        metrics = {}
                        for lab, v in mean.items():
                            if lab != "0":
                                metrics["final_dice_%s" % CLASS_NAMES.get(int(lab), lab)] = v["Dice"]
                                if "Hausdorff Distance 95" in v:
                                    metrics["final_hd95_%s" % CLASS_NAMES.get(int(lab), lab)] = v["Hausdorff Distance 95"]
                        metrics["final_dice_mean"] = float(np.mean(
                            [v for k, v in metrics.items() if k.startswith("final_dice_")]))
                        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if not np.isnan(v)})
                        mlflow.log_artifact(summary)
                    except Exception as e:
                        print("MLflow final log failed (%s: %s)" % (type(e).__name__, e))
        return ret


class nnUNetTrainerV2_MedNeXt_S_kernel3_ES(MLflowEarlyStoppingMixin, nnUNetTrainerV2_MedNeXt_S_kernel3):
    pass


class nnUNetTrainerV2_MedNeXt_B_kernel3_ES(MLflowEarlyStoppingMixin, nnUNetTrainerV2_MedNeXt_B_kernel3):
    pass


class nnUNetTrainerV2_MedNeXt_M_kernel3_ES(MLflowEarlyStoppingMixin, nnUNetTrainerV2_MedNeXt_M_kernel3):
    pass


class nnUNetTrainerV2_MedNeXt_L_kernel3_ES(MLflowEarlyStoppingMixin, nnUNetTrainerV2_MedNeXt_L_kernel3):
    pass


class nnUNetTrainerV2_MedNeXt_B_kernel5_ES(MLflowEarlyStoppingMixin, nnUNetTrainerV2_MedNeXt_B_kernel5):
    pass


class nnUNetTrainerV2_MedNeXt_L_kernel5_ES(MLflowEarlyStoppingMixin, nnUNetTrainerV2_MedNeXt_L_kernel5):
    pass


# fixed 250-epoch schedule without early stopping, last-epoch model validated: the protocol used for the nnU-Net runs
class nnUNetTrainerV2_MedNeXt_B_kernel3_250ep(MLflowEarlyStoppingMixin, nnUNetTrainerV2_MedNeXt_B_kernel3):
    ES_ENABLED = False
    LOAD_BEST_AFTER = False
