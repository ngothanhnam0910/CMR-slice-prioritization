"""E52 annotation-protocol check (GT only): RV/LV EDV, ESV, EF and labelled-slice counts per dataset."""
import glob, os, re, numpy as np, pandas as pd, nibabel as nib
from concurrent.futures import ProcessPoolExecutor
ACDC = "@NNUNET_DATA@/raw/nnUNet_raw_data/Task027_ACDC/"
def stats(f):
    im = nib.load(f); a = np.asarray(im.dataobj).astype(np.uint8); v = np.prod(im.header.get_zooms()[:3]) / 1000
    r = {"file": f, "thick": im.header.get_zooms()[2], "nz": a.shape[2]}
    for lab, n in ((1, "RV"), (3, "LV"), (2, "MYO")):
        m = a == lab; r[n + "_ml"] = m.sum() * v; r[n + "_slices"] = int(m.any((0, 1)).sum())
    return r
rows = []
for f in sorted(glob.glob(ACDC + "labelsTr/*.nii.gz") + glob.glob(ACDC + "labelsTs/*.nii.gz")):
    p, fr = re.match(r".*(patient\d+)_frame(\d+)", f).groups(); rows.append(("ACDC", p, int(fr), f))
for ds, src in (("M&Ms-1", "@MNMS1_DIR@/nnunet"), ("M&Ms-2", "@MNMS2_DIR@/nnunet")):
    man = pd.read_csv(src + "/manifest.csv")
    for c, code, ph in man[["case", "code", "phase"]].values: rows.append((ds, code, ph, f"{src}/labelsTs/{c}.nii.gz"))
with ProcessPoolExecutor(16) as ex: S = list(ex.map(stats, [r[3] for r in rows]))
D = pd.DataFrame(S); D["ds"], D["pat"], D["ph"] = [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows]
a = D.ds == "ACDC"; first = D[a].groupby("pat").ph.transform("min"); D.loc[a, "ph"] = np.where(D[a].ph == first, "ED", "ES")
out = []
for ds, g in D.groupby("ds"):
    ed, es = g[g.ph == "ED"].set_index("pat"), g[g.ph == "ES"].set_index("pat")
    r = {"dataset": ds, "n": len(ed), "thick_mm": ed.thick.median(), "slices": ed.nz.median()}
    for s in ("RV", "LV"):
        r[s + "_EDV"], r[s + "_ESV"] = ed[s + "_ml"].mean(), es[s + "_ml"].mean()
        r[s + "_EF"] = (100 * (ed[s + "_ml"] - es[s + "_ml"]) / ed[s + "_ml"]).mean()
        r[s + "_sl_ED"], r[s + "_sl_ES"] = ed[s + "_slices"].mean(), es[s + "_slices"].mean()
    r["RV_minus_LV_slices_ES"] = (es.RV_slices - es.LV_slices).mean()
    out.append(r)
T = pd.DataFrame(out).round(2); print(T.T.to_string())
T.to_csv("@OUT_DIR@/qc/e52_gt_protocol.csv", index=False)
