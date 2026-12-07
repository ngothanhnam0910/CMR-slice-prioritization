import numpy as np
from nnunet.experiment_planning.experiment_planner_baseline_2DUNet_v21 import ExperimentPlanner2D_v21
from nnunet.paths import *


class ExperimentPlanner2D_v21_trgSp075mm(ExperimentPlanner2D_v21):
    """Same as ExperimentPlanner2D_v21 but resamples in-plane to 0.75 x 0.75 mm (ACDC default ~1.56 mm) so we can test whether
    a finer working resolution alone helps small structures. The through-plane target is left as in the default plan.
    Data and plans get their own identifiers so they co-exist with the default 2D plan."""

    def __init__(self, folder_with_cropped_data, preprocessed_output_folder):
        super(ExperimentPlanner2D_v21_trgSp075mm, self).__init__(folder_with_cropped_data, preprocessed_output_folder)
        self.data_identifier = "nnUNetData_plans_v2.1_trgSp075mm_2D"
        self.plans_fname = join(self.preprocessed_output_folder, "nnUNetPlansv2.1_trgSp075mm_plans_2D.pkl")

    def get_target_spacing(self):
        target = np.array(super(ExperimentPlanner2D_v21_trgSp075mm, self).get_target_spacing(), dtype=float)
        target[1:] = 0.75
        return target
