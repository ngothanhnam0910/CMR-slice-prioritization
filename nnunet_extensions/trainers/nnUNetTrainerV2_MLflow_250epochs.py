from nnunet.training.network_training.nnUNetTrainerV2_MLflow import nnUNetTrainerV2_MLflow


class nnUNetTrainerV2_MLflow_250epochs(nnUNetTrainerV2_MLflow):
    """Same as nnUNetTrainerV2_MLflow but with a 250-epoch poly-LR schedule (250 iterations/epoch as usual)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_num_epochs = 250
