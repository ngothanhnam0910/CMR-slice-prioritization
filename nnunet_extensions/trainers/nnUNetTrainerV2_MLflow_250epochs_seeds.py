from nnunet.training.network_training.nnUNetTrainerV2_MLflow_250epochs import nnUNetTrainerV2_MLflow_250epochs
from nnunet.training.network_training.nnUNetTrainerV2_MLflow_250epochs_SampleDice import nnUNetTrainerV2_MLflow_250epochs_SampleDice


# Same behaviour as the parent; the class name only selects a separate output folder, so repeated runs (different random
# initialisation / sampling) never overwrite each other. nnUNetTrainerV2_MLflow_250epochs_rep2 lives in its own module.
class nnUNetTrainerV2_MLflow_250epochs_rep3(nnUNetTrainerV2_MLflow_250epochs):
    pass


class nnUNetTrainerV2_MLflow_250epochs_SampleDice_rep2(nnUNetTrainerV2_MLflow_250epochs_SampleDice):
    pass


class nnUNetTrainerV2_MLflow_250epochs_SampleDice_rep3(nnUNetTrainerV2_MLflow_250epochs_SampleDice):
    pass
