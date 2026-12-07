import os
from contextlib import contextmanager

import numpy as np
from batchgenerators.utilities.file_and_folder_operations import isfile, join, load_json

from nnunet.training.network_training.nnUNetTrainerV2 import nnUNetTrainerV2

# fg class names for the ACDC Task027 label map (1 RV, 2 MLV, 3 LVC)
CLASS_NAMES = {1: "RV", 2: "Myo", 3: "LV"}


class nnUNetTrainerV2_MLflow(nnUNetTrainerV2):
    """nnUNetTrainerV2 + MLflow logging (per-epoch metrics and final validation Dice).

    MLFLOW_TRACKING_URI (default http://127.0.0.1:5000) and MLFLOW_EXPERIMENT_NAME (default nnUNet-ACDC) are read from
    the environment. One MLflow run per (config, fold); the run id is stored in <fold dir>/mlflow_run_id.txt so that
    -c (continue) and the post-training validation append to the same run. MLflow errors never stop the training.
    """

    def _mlflow_cfg(self):
        return "3d_fullres" if getattr(self, "threeD", False) else "2d"

    @contextmanager
    def _mlflow_run(self):
        try:
            import mlflow
            mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
            mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT_NAME", "nnUNet-ACDC"))
            id_file = join(self.output_folder, "mlflow_run_id.txt")
            run_id = open(id_file).read().strip() if isfile(id_file) else None
            name = "%s-fold%s" % (self._mlflow_cfg(), self.fold)
            if self.max_num_epochs != 1000:
                name += "-%dep" % self.max_num_epochs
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
        mlflow.set_tags({"model": "nnUNet-v1", "config": self._mlflow_cfg(), "trainer": self.__class__.__name__,
                         "task": self.plans.get("dataset_name", ""), "split": "patient-level, stratified by group"})
        mlflow.log_params({
            "fold": self.fold, "max_num_epochs": self.max_num_epochs, "initial_lr": self.initial_lr,
            "batch_size": stage["batch_size"], "patch_size": str(list(stage["patch_size"])),
            "spacing": str(list(np.round(stage["current_spacing"], 4))),
            "n_train": len(self.dataset_tr), "n_val": len(self.dataset_val),
            "weight_decay": self.weight_decay, "fp16": self.fp16,
        })

    def run_training(self):
        with self._mlflow_run() as mlflow:
            self._mlflow = mlflow
            try:
                return super().run_training()
            finally:
                try:
                    if mlflow is not None:
                        p = join(self.output_folder, "progress.png")
                        if isfile(p):
                            mlflow.log_artifact(p)
                except Exception:
                    pass
                self._mlflow = None

    def finish_online_evaluation(self):
        # per-class global Dice (same formula as the parent), computed before the parent resets the accumulators
        per_class = None
        try:
            tp, fp, fn = (np.sum(x, 0) for x in (self.online_eval_tp, self.online_eval_fp, self.online_eval_fn))
            per_class = 2 * tp / (2 * tp + fp + fn + 1e-8)
        except Exception:
            pass
        super().finish_online_evaluation()
        mlflow = getattr(self, "_mlflow", None)
        if mlflow is None:
            return
        try:
            m = {"train_loss": self.all_tr_losses[-1], "val_loss": self.all_val_losses[-1],
                 "val_dice_mean": self.all_val_eval_metrics[-1],
                 "lr": self.optimizer.param_groups[0]["lr"]}
            if per_class is not None:
                for i, d in enumerate(per_class, start=1):
                    m["val_dice_%s" % CLASS_NAMES.get(i, "c%d" % i)] = float(d)
            mlflow.log_metrics({k: float(v) for k, v in m.items()}, step=self.epoch)
        except Exception as e:
            print("MLflow log failed (%s: %s)" % (type(e).__name__, e))

    def validate(self, *args, **kwargs):
        ret = super().validate(*args, **kwargs)
        # final 5-fold-CV-style numbers: mean Dice per class over the held-out cases of this fold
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
                        dices = [v for k, v in metrics.items() if k.startswith("final_dice_")]
                        metrics["final_dice_mean"] = float(np.mean(dices))
                        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if not np.isnan(v)})
                        mlflow.log_artifact(summary)
                    except Exception as e:
                        print("MLflow final log failed (%s: %s)" % (type(e).__name__, e))
        return ret
