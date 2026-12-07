"""E21 variant B: rotate in-plane axes by 270 deg (np.rot90 k=3 on axes (0,1)) for every subject, image and GT identically; spacing swapped for odd k."""
import os
from multiprocessing import Pool
import numpy as np, pandas as pd, nibabel as nib
A = "@MNMS2_DIR@/nnunet"; B = "@MNMS2_DIR@/nnunet_B"


def one(case):
    for sub, name in (("imagesTs", f"{case}_0000.nii.gz"), ("labelsTs", f"{case}.nii.gz")):
        im = nib.load(f"{A}/{sub}/{name}")
        x = np.ascontiguousarray(np.rot90(np.asanyarray(im.dataobj), 3, axes=(0, 1)))
        z = [float(v) for v in im.header.get_zooms()[:3]]; z[0], z[1] = z[1], z[0]
        o = nib.Nifti1Image(x.astype(im.get_data_dtype()), np.diag(z + [1.0])); o.header.set_zooms(z)
        nib.save(o, f"{B}/{sub}/{name}")


if __name__ == "__main__":
    os.makedirs(f"{B}/imagesTs", exist_ok=True); os.makedirs(f"{B}/labelsTs", exist_ok=True)
    m = pd.read_csv(f"{A}/manifest.csv"); m.to_csv(f"{B}/manifest.csv", index=False)
    with Pool(12) as p: p.map(one, m.case.tolist())
    print("done", len(m))
