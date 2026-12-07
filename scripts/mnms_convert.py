"""E17-EXT: M&Ms-1 official release -> nnU-Net v1 raw layout, ACDC conventions.
Per labelled case (ED != ES in the CSV; the 25 'Training/Unlabeled' cases are excluded, see integrity check):
  imagesTs/{code}_frame{t:02d}_0000.nii.gz  (3D float32, t = 0-based index of the ED / ES frame)
  labelsTs/{code}_frame{t:02d}.nii.gz       (uint8, labels remapped M&Ms 1=LV,2=MYO,3=RV -> ACDC 1=RV,2=Myo,3=LV)
  manifest.csv                              (case, code, phase, vendor, pathology, centre, split)
Array orientation is kept as stored (checked against ACDC in orientation_check.txt: no flip/rotation needed).
usage: OMP_NUM_THREADS=1 python scripts/mnms_convert.py"""
import glob, os
from multiprocessing import Pool
import numpy as np, pandas as pd, nibabel as nib

MN = "@MNMS1_DIR@/raw/MnM"
OUT = "@MNMS1_DIR@/nnunet"
LUT = np.array([0, 3, 2, 1], dtype=np.uint8)           # M&Ms -> ACDC label ids


def one(args):
    code, ed, es = args
    f = (glob.glob(f"{MN}/*/{code}/{code}_sa.nii") + glob.glob(f"{MN}/*/*/{code}/{code}_sa.nii"))[0]
    im = nib.load(f)
    gt = nib.load(f.replace("_sa.nii", "_sa_gt.nii"))
    z = [float(v) for v in im.header.get_zooms()[:3]]
    aff = np.diag(z + [1.0])
    rows = []
    for ph, t in (("ED", ed), ("ES", es)):
        case = f"{code}_frame{t:02d}"
        x = np.asarray(im.dataobj[..., t], dtype=np.float32)
        g = LUT[np.rint(np.asarray(gt.dataobj[..., t])).astype(np.uint8)]
        a = nib.Nifti1Image(x, aff); a.header.set_zooms(z)
        b = nib.Nifti1Image(g, aff); b.header.set_zooms(z); b.header.set_data_dtype(np.uint8)
        nib.save(a, f"{OUT}/imagesTs/{case}_0000.nii.gz")
        nib.save(b, f"{OUT}/labelsTs/{case}.nii.gz")
        rows.append({"case": case, "code": code, "phase": ph, "split": f.split("/MnM/")[1].split("/" + code)[0]})
    return rows


if __name__ == "__main__":
    os.makedirs(f"{OUT}/imagesTs", exist_ok=True); os.makedirs(f"{OUT}/labelsTs", exist_ok=True)
    info = pd.read_csv(f"{MN}/211230_MnMs_Dataset_information_diagnosis_opendataset.csv", index_col=0)
    info = info[info.ED != info.ES]
    with Pool(12) as p:
        rows = [r for rs in p.map(one, [(r["External code"], int(r.ED), int(r.ES)) for _, r in info.iterrows()]) for r in rs]
    m = pd.DataFrame(rows).merge(info.rename(columns={"External code": "code"})[["code", "Vendor", "VendorName", "Centre", "Pathology"]], on="code")
    m.to_csv(f"{OUT}/manifest.csv", index=False)
    print(len(m), "cases written;", m.Vendor.value_counts().sort_index().to_dict(), "patients", m.code.nunique())
