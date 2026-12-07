"""Reading cases: NIfTI -> (array z,y,x, spacing z,y,x, geometry) and matching pred / gt / image by case id."""
import os
from dataclasses import dataclass

import numpy as np
import SimpleITK as sitk

sitk.ProcessObject.SetGlobalWarningDisplay(False)   # ACDC headers trigger harmless 'unexpected scales in sform' warnings


@dataclass
class Vol:
    arr: np.ndarray          # (z, y, x)
    spacing: tuple           # (z, y, x) in mm
    origin: tuple
    direction: tuple


def read(path):
    img = sitk.ReadImage(path)
    return Vol(sitk.GetArrayFromImage(img), tuple(img.GetSpacing()[::-1]), img.GetOrigin(), img.GetDirection())


def check_same_grid(a, b, what):
    if a.arr.shape != b.arr.shape:
        raise ValueError("%s: shape %s != %s" % (what, a.arr.shape, b.arr.shape))
    if not np.allclose(a.spacing, b.spacing, atol=1e-3):
        raise ValueError("%s: spacing %s != %s" % (what, a.spacing, b.spacing))
    if not np.allclose(a.direction, b.direction, atol=1e-3):
        raise ValueError("%s: orientation differs" % what)


def case_ids(directory):
    return sorted(f[:-7] for f in os.listdir(directory) if f.endswith(".nii.gz") and not f.endswith("_0000.nii.gz"))


def find_image(images_dir, case):
    for name in (case + "_0000.nii.gz", case + ".nii.gz"):
        p = os.path.join(images_dir, name)
        if os.path.isfile(p):
            return p
    return None


def match(pred_dir, gt_dir):
    """-> (matched ids, only_in_pred, only_in_gt)"""
    p, g = set(case_ids(pred_dir)), set(case_ids(gt_dir))
    return sorted(p & g), sorted(p - g), sorted(g - p)
