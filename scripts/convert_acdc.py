"""ACDC (.nii, training/ + testing/) -> nnU-Net v1 Task027_ACDC.

- training/: imagesTr + labelsTr (ED & ES frames, 2 volumes per patient)
- testing/ : imagesTs + labelsTs (GT kept aside, only for the final evaluation)
- splits_final.pkl: 5-fold split by PATIENT, stratified by pathology group
  (20 patients/group -> 4 val patients/group/fold), so ED/ES of one patient never straddle train/val.
"""
import gzip
import os
import shutil
import sys
from collections import OrderedDict

import numpy as np
from batchgenerators.utilities.file_and_folder_operations import (
    join, maybe_mkdir_p, save_json, save_pickle, subdirs)
from sklearn.model_selection import StratifiedKFold

SRC = "@ACDC_DIR@/extracted/database"
TASK = "Task027_ACDC"
RAW = os.environ["nnUNet_raw_data_base"]
PREP = os.environ["nnUNet_preprocessed"]
out = join(RAW, "nnUNet_raw_data", TASK)


def gz_copy(src, dst):
    with open(src, "rb") as f, gzip.open(dst, "wb", compresslevel=3) as g:
        shutil.copyfileobj(f, g)


def frames(pdir):
    """(case_id, image, gt) for each annotated frame of a patient dir."""
    res = []
    for f in sorted(os.listdir(pdir)):
        if f.endswith(".nii") and "_gt" not in f and "_4d" not in f:
            res.append((f[:-4], join(pdir, f), join(pdir, f[:-4] + "_gt.nii")))
    return res


def group_of(pdir):
    for line in open(join(pdir, "Info.cfg")):
        if line.startswith("Group:"):
            return line.split(":")[1].strip()


for d in ("imagesTr", "labelsTr", "imagesTs", "labelsTs"):
    maybe_mkdir_p(join(out, d))

train_cases, test_cases, patient_group = [], [], OrderedDict()
for pdir in sorted(subdirs(join(SRC, "training"), join=True, prefix="patient")):
    patient_group[os.path.basename(pdir)] = group_of(pdir)
    for cid, img, gt in frames(pdir):
        assert os.path.isfile(gt), gt
        gz_copy(img, join(out, "imagesTr", cid + "_0000.nii.gz"))
        gz_copy(gt, join(out, "labelsTr", cid + ".nii.gz"))
        train_cases.append(cid)
for pdir in sorted(subdirs(join(SRC, "testing"), join=True, prefix="patient")):
    for cid, img, gt in frames(pdir):
        gz_copy(img, join(out, "imagesTs", cid + "_0000.nii.gz"))
        gz_copy(gt, join(out, "labelsTs", cid + ".nii.gz"))
        test_cases.append(cid)

dj = OrderedDict()
dj["name"] = "ACDC"
dj["description"] = "cardiac cine MRI segmentation"
dj["tensorImageSize"] = "3D"
dj["reference"] = "see ACDC challenge"
dj["licence"] = "see ACDC challenge"
dj["release"] = "0.0"
dj["modality"] = {"0": "MRI"}
dj["labels"] = {"0": "background", "1": "RV", "2": "MLV", "3": "LVC"}
dj["numTraining"] = len(train_cases)
dj["numTest"] = len(test_cases)
dj["training"] = [{"image": "./imagesTr/%s.nii.gz" % c, "label": "./labelsTr/%s.nii.gz" % c} for c in train_cases]
dj["test"] = ["./imagesTs/%s.nii.gz" % c for c in test_cases]
save_json(dj, join(out, "dataset.json"))
print("train volumes %d (%d patients), test volumes %d" % (len(train_cases), len(patient_group), len(test_cases)))

# 5-fold by patient, stratified by group
patients = np.array(list(patient_group.keys()))
groups = np.array([patient_group[p] for p in patients])
splits = []
for tr, va in StratifiedKFold(5, shuffle=True, random_state=12345).split(patients, groups):
    s = OrderedDict()
    s["train"] = np.array([c for c in train_cases if c[:10] in set(patients[tr])])
    s["val"] = np.array([c for c in train_cases if c[:10] in set(patients[va])])
    assert not set(s["train"]) & set(s["val"])
    splits.append(s)
    print("fold: %d train / %d val volumes; val groups %s" % (
        len(s["train"]), len(s["val"]), dict(zip(*np.unique(groups[va], return_counts=True)))))
pdir_prep = join(PREP, TASK)
maybe_mkdir_p(pdir_prep)
save_pickle(splits, join(pdir_prep, "splits_final.pkl"))
print("wrote", join(pdir_prep, "splits_final.pkl"))
