"""E69: nnU-Net v1 tasks on the ORGANISERS' splits. Task032_MnMs1Off (M&Ms-1), Task033_MnMs2Off (M&Ms-2).
imagesTr/labelsTr = official training + validation (symlinks); fold 0 = train: official training, val: official validation.
Official testing subjects are NOT put into the task; their images are linked to @NNUNET_DATA@/E69_input/<m1|m2>_test for prediction.
usage: python make_mnms_tasks_official.py            (build tasks + test inputs + split csv)
       python make_mnms_tasks_official.py --write_splits   (after nnUNet_plan_and_preprocess)"""
import argparse, json, os, pickle
import numpy as np, pandas as pd
ND = "@NNUNET_DATA@/"
RAW = ND + "raw/nnUNet_raw_data"; PRE = ND + "preprocessed"


def off_split(t, man):
    if t == "m1": return man.split.map({"Training/Labeled": "train", "Validation": "val", "Testing": "test"})
    n = man.code.str[3:].astype(int)
    return pd.Series(np.where(n <= 160, "train", np.where(n <= 200, "val", "test")), index=man.index)


SETS = {"Task032_MnMs1Off": ("m1", "@MNMS1_DIR@/nnunet"), "Task033_MnMs2Off": ("m2", "@MNMS2_DIR@/nnunet")}


def build(task, t, src):
    man = pd.read_csv(os.path.join(src, "manifest.csv")); man["osplit"] = off_split(t, man)
    assert man.osplit.notna().all()
    d = os.path.join(RAW, task); ti = ND + f"E69_input/{t}_test"
    for sub in (d + "/imagesTr", d + "/labelsTr", ti): os.makedirs(sub, exist_ok=True)
    tr = man[man.osplit != "test"].case.tolist(); ts = man[man.osplit == "test"].case.tolist()
    for c in tr:
        for s, dst, suf in (("imagesTs", "imagesTr", "_0000"), ("labelsTs", "labelsTr", "")):
            a = os.path.join(src, s, c + suf + ".nii.gz"); b = os.path.join(d, dst, c + suf + ".nii.gz"); assert os.path.exists(a), a
            if not os.path.lexists(b): os.symlink(a, b)
    for c in ts:
        a = os.path.join(src, "imagesTs", c + "_0000.nii.gz"); b = os.path.join(ti, c + "_0000.nii.gz"); assert os.path.exists(a), a
        if not os.path.lexists(b): os.symlink(a, b)
    json.dump({"name": task, "description": "E69 official challenge split", "tensorImageSize": "3D", "modality": {"0": "MRI"},
               "labels": {"0": "background", "1": "RV", "2": "MLV", "3": "LVC"}, "numTraining": len(tr), "numTest": 0,
               "training": [{"image": f"./imagesTr/{c}.nii.gz", "label": f"./labelsTr/{c}.nii.gz"} for c in tr], "test": []},
              open(os.path.join(d, "dataset.json"), "w"), indent=2)
    p = man.drop_duplicates("code")[["code", "osplit"]]; p.to_csv(os.path.join(d, "split_E69.csv"), index=False)
    print(task, "subjects", p.osplit.value_counts().to_dict(), "| volumes train+val", len(tr), "test", len(ts))


def write_splits(task, t, src):
    man = pd.read_csv(os.path.join(src, "manifest.csv")); man["osplit"] = off_split(t, man)
    sp = {k: np.array(sorted(man.case[man.osplit == k])) for k in ("train", "val")}
    out = os.path.join(PRE, task, "splits_final.pkl"); pickle.dump([{"train": sp["train"], "val": sp["val"]}], open(out, "wb"))
    print("wrote", out, {k: len(v) for k, v in sp.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--write_splits", action="store_true"); a = ap.parse_args()
    for task, (t, src) in SETS.items(): (write_splits if a.write_splits else build)(task, t, src)
