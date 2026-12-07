"""E21 amendment: orientation calibration. Step A: write 8 transformed copies of the ED images of the calibration subjects. Step B (--score): Dice of LV/Myo.
usage: python scripts/mnms2_orient.py prep | score"""
import os, sys, glob
import numpy as np, pandas as pd, nibabel as nib
import SimpleITK as sitk

R = "@MNMS2_DIR@/raw/MnM2/dataset"
ND = "@NNUNET_DATA@"
CAL = ND + "/pred_mnms2/orient_cal"
G1 = {"IAR", "IAL", "IRA", "IRP"}; G2 = {"ARI", "ARS"}
LUT = np.array([0, 3, 2, 1], dtype=np.uint8)


def T(x, k, flip):
    """in-plane dihedral transform of a 3D array (x,y,z)"""
    if flip:
        x = x[::-1]
    return np.ascontiguousarray(np.rot90(x, k, axes=(0, 1)))


def groups():
    v = pd.read_csv("@OUT_DIR@/mnms2/lvrv_vectors.csv", dtype={"sid": str})
    v["grp"] = np.where(v.ax.isin(G1), "G1", np.where(v.ax.isin(G2), "G2", "other"))
    return v


if __name__ == "__main__":
    v = groups()
    cal = pd.concat([v[v.grp == g].sort_values("sid").head(20) for g in ("G1", "G2")])
    if sys.argv[1] == "prep":
        for k in range(4):
            for fl in (0, 1):
                os.makedirs(f"{CAL}/in_{k}{fl}", exist_ok=True)
        for _, r in cal.iterrows():
            im = nib.load(f"{R}/{r.sid}/{r.sid}_SA_ED.nii"); x = np.asarray(im.dataobj, dtype=np.float32)
            zz = [float(a) for a in im.header.get_zooms()[:3]]
            for k in range(4):
                for fl in (0, 1):
                    y = T(x, k, fl); z = zz.copy()
                    if k % 2: z[0], z[1] = z[1], z[0]
                    a = nib.Nifti1Image(y, np.diag(z + [1.0])); a.header.set_zooms(z)
                    nib.save(a, f"{CAL}/in_{k}{fl}/{r.grp}_{r.sid}_0000.nii.gz")
        print("prepared", len(cal))
    else:
        rows = []
        for _, r in cal.iterrows():
            g = np.rint(np.asanyarray(nib.load(f"{R}/{r.sid}/{r.sid}_SA_ED_gt.nii").dataobj)).astype(np.uint8)
            g = LUT[g]
            for k in range(4):
                for fl in (0, 1):
                    p = sitk.GetArrayFromImage(sitk.ReadImage(f"{CAL}/out_{k}{fl}/{r.grp}_{r.sid}.nii.gz"))      # (z,y,x)
                    p = np.transpose(p, (2, 1, 0))
                    gg = T(g, k, fl)
                    dd = {}
                    for nm, l in (("lv", 3), ("myo", 2)):
                        a, b = p == l, gg == l
                        dd[nm] = 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)
                    rows.append(dict(grp=r.grp, sid=r.sid, k=k, flip=fl, lv=dd["lv"], myo=dd["myo"], score=(dd["lv"] + dd["myo"]) / 2))
        d = pd.DataFrame(rows); d.to_csv("@OUT_DIR@/mnms2/orient_calibration.csv", index=False)
        t = d.groupby(["grp", "k", "flip"]).score.mean().reset_index()
        for g, x in t.groupby("grp"):
            x = x.sort_values("score", ascending=False)
            print(g, "\n", x.head(4).round(3).to_string(index=False))
