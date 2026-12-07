from nnunet.training.loss_functions.dice_loss import DC_and_CE_loss
from nnunet.training.network_training.nnUNetTrainerV2_MLflow_250epochs import nnUNetTrainerV2_MLflow_250epochs


class nnUNetTrainerV2_MLflow_250epochs_SampleDice(nnUNetTrainerV2_MLflow_250epochs):
    """Same as nnUNetTrainerV2_MLflow_250epochs but the Dice term is computed per sample (= per 2D slice) instead of
    pooled over the whole batch of 56 slices, so small structures on a slice are not drowned by large ones."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_dice = False
        self.loss = DC_and_CE_loss({'batch_dice': False, 'smooth': 1e-5, 'do_bg': False}, {})
