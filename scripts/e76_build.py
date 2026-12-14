"""E76 step 1 (docs/PREREGISTRATION_LOG.md 'E76'): mean-softmax ensembles of the three existing training runs + per-slice disagreement (MI, STD of the RV probability).
usage: OMP_NUM_THREADS=1 python scripts/e76_build.py -> nnUNet_data/pred_E76/<mode>_ens_npz/*.npz, qc/e76_disagree.pkl"""
import os, pickle
from multiprocessing import Pool
import numpy as np, SimpleITK as sitk

ND = "@NNUNET_DATA@/"
SA = "@OUT_DIR@/qc/"
OUT = ND + "pred_E76/"
M1GT = "@MNMS1_DIR@/nnunet/labelsTs"
M2GT = "@MNMS2_DIR@/nnunet/labelsTs"
M2BGT = "@MNMS2_DIR@/nnunet_B/labelsTs"
ENS = {
    "m1": ([ND + f"pred_mnms/S{i}_npz/" for i in (1, 2, 3)], M1GT),
    "m2A": ([ND + f"pred_mnms2/A_S{i}_npz/" for i in (1, 2, 3)], M2GT),
    "m2B": ([ND + f"pred_mnms2/B_S{i}_npz/" for i in (1, 2, 3)], M2BGT),
    "e52m1": ([ND + "pred_E69/m1_2d_npz/", ND + "pred_E69/m1_2d_rep2_npz/", ND + "pred_E69/m1_2d_rep3_npz/"], M1GT),
    "e52m2": ([ND + "pred_E69/m2_2d_npz/", ND + "pred_E69/m2_2d_rep2_npz/", ND + "pred_E69/m2_2d_rep3_npz/"], M2GT),
}
CLS = 1  # RV


def full_softmax(sdir, case, shape):
    sm = np.load(sdir + case + ".npz")["softmax"].astype(np.float32)
    if sm.shape[1:] != shape:  # nnU-Net v1 stores the softmax inside the non-zero crop
        bb = pickle.load(open(sdir + case + ".pkl", "rb"))["crop_bbox"]
        full = np.zeros((sm.shape[0],) + shape, np.float32); full[0] = 1.0
        full[(slice(None),) + tuple(slice(lo, hi) for lo, hi in bb)] = sm; sm = full
    return sm


def hb(p):
    p = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def job(args):
    mode, case = args
    dirs, gt = ENS[mode]
    img = sitk.ReadImage(f"{gt}/{case}.nii.gz"); sx, sy, _ = img.GetSpacing(); shape = sitk.GetArrayFromImage(img).shape
    sms = [full_softmax(d, case, shape) for d in dirs]
    mean = np.mean(sms, axis=0)
    np.savez_compressed(f"{OUT}{mode}_ens_npz/{case}.npz", softmax=mean.astype(np.float16))
    pr = np.stack([s[CLS] for s in sms]); pm = pr.mean(0); Z = pm.shape[0]; a = sx * sy
    mi = (hb(pm) - hb(pr).mean(0)).reshape(Z, -1).sum(1) * a
    sd = pr.std(0).reshape(Z, -1).sum(1) * a
    return (mode, case), (mi, sd)


if __name__ == "__main__":
    jobs = []
    for mode, (dirs, gt) in ENS.items():
        os.makedirs(f"{OUT}{mode}_ens_npz", exist_ok=True)
        cases = sorted(f[:-4] for f in os.listdir(dirs[0]) if f.endswith(".npz"))
        for d in dirs[1:]:
            assert set(cases) == {f[:-4] for f in os.listdir(d) if f.endswith(".npz")}, (mode, d)
        jobs += [(mode, c) for c in cases]
        print(mode, len(cases), "cases", flush=True)
    with Pool(24) as p: res = dict(p.map(job, jobs, chunksize=4))
    pickle.dump(res, open(SA + "e76_disagree.pkl", "wb"))
    print("done", len(res), flush=True)
