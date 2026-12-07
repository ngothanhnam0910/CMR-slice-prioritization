"""E21: M&Ms-2 (SA ED/ES) integrity checks + conversion to nnU-Net layout with ACDC label ids. Criteria in docs/PREREGISTRATION_LOG.md 'E21'.
Stops before conversion if the label convention is not confirmed by the data. No model, no outcome metric.
usage: OMP_NUM_THREADS=1 python scripts/mnms2_prep.py"""
import os
from multiprocessing import Pool
import numpy as np, pandas as pd, nibabel as nib
from scipy import ndimage as ndi

RAW = "@MNMS2_DIR@/raw/MnM2"
OUT = "@MNMS2_DIR@/nnunet"
SA = "@OUT_DIR@/mnms2"
REF = np.array([-0.97, 0.25])        # ACDC mean unit LV->RV direction in array coords (orientation_check.txt)
LUT = np.array([0, 3, 2, 1], dtype=np.uint8)


def enclosure(g, lv, my, rv):
    r = {}
    for nm, l in (("lv", lv), ("rv", rv)):
        m = g == l
        if not m.any():
            return None
        ring = ndi.binary_dilation(m, structure=np.ones((3, 3, 1)), iterations=2) & ~m
        r[f"cov_{nm}"] = float((g[ring] == my).mean())
    vs = []
    for z in range(g.shape[2]):
        a, b = g[..., z] == lv, g[..., z] == rv
        if a.sum() > 20 and b.sum() > 20:
            vs.append(np.array(ndi.center_of_mass(b)) - np.array(ndi.center_of_mass(a)))
    if vs:
        v = np.mean(vs, axis=0); v /= np.linalg.norm(v); r["cos"] = float(v @ REF)
    return r


def one(sid):
    d = f"{RAW}/dataset/{sid}"
    r = {"sid": sid}
    for ph in ("ED", "ES"):
        f, gf = f"{d}/{sid}_SA_{ph}.nii", f"{d}/{sid}_SA_{ph}_gt.nii"
        if not (os.path.exists(f) and os.path.exists(gf)):
            r["missing"] = True; return r
        im, gt = nib.load(f), nib.load(gf)
        g = np.rint(np.asanyarray(gt.dataobj)).astype(np.uint8)
        r[f"shape_ok_{ph}"] = im.shape == gt.shape and len(im.shape) == 3
        r[f"labels_{ph}"] = ",".join(map(str, np.unique(g)))
        z = im.header.get_zooms()[:3]
        r[f"sx_{ph}"], r[f"sz_{ph}"] = float(z[0]), float(z[2])
        vox = float(np.prod(z)) / 1000
        for l in (1, 2, 3):
            r[f"v{l}_{ph}"] = float((g == l).sum() * vox)
        r[f"nz_{ph}"] = int((g > 0).any(axis=(0, 1)).sum())
        e = enclosure(g, 1, 2, 3)
        if e:
            for k, v in e.items():
                r[f"{k}_{ph}"] = v
    return r


def conv(args):
    sid, tag = args
    d = f"{RAW}/dataset/{sid}"
    rows = []
    for ph, t in (("ED", 0), ("ES", 1)):
        im = nib.load(f"{d}/{sid}_SA_{ph}.nii"); gt = nib.load(f"{d}/{sid}_SA_{ph}_gt.nii")
        z = [float(v) for v in im.header.get_zooms()[:3]]
        aff = np.diag(z + [1.0])
        x = np.asarray(im.dataobj, dtype=np.float32)
        g = LUT[np.rint(np.asarray(gt.dataobj)).astype(np.uint8)]
        case = f"M2S{sid}_frame{t:02d}"
        a = nib.Nifti1Image(x, aff); a.header.set_zooms(z)
        b = nib.Nifti1Image(g, aff); b.header.set_zooms(z); b.header.set_data_dtype(np.uint8)
        nib.save(a, f"{OUT}/imagesTs/{case}_0000.nii.gz"); nib.save(b, f"{OUT}/labelsTs/{case}.nii.gz")
        rows.append({"case": case, "code": f"M2S{sid}", "phase": ph})
    return rows


if __name__ == "__main__":
    os.makedirs(SA, exist_ok=True)
    info = pd.read_csv(f"{RAW}/dataset_information.csv", nrows=360, dtype=str)
    info["sid"] = info.SUBJECT_CODE.astype(int).map(lambda i: f"{i:03d}")
    with Pool(12) as p:
        res = pd.DataFrame(p.map(one, info.sid.tolist()))
    d = res.merge(info[["sid", "DISEASE", "VENDOR", "SCANNER", "FIELD"]], on="sid")
    d.to_csv(f"{SA}/integrity.csv", index=False)
    ok = d[~d.get("missing", pd.Series(False, index=d.index)).fillna(False).astype(bool)].copy()
    lines = []
    P = lambda *a: (print(*a), lines.append(" ".join(map(str, a))))
    P(f"subjects in csv {len(info)}; with SA ED+ES volumes and GT: {len(ok)}")
    P("disease:", d.DISEASE.value_counts().to_dict(), " vendor:", d.VENDOR.value_counts().to_dict())
    P("geometry match ED/ES:", int(ok.shape_ok_ED.sum()), int(ok.shape_ok_ES.sum()))
    P("label sets ED:", ok.labels_ED.value_counts().to_dict())
    P("in-plane spacing mm min/med/max:", round(ok.sx_ED.min(), 2), round(ok.sx_ED.median(), 2), round(ok.sx_ED.max(), 2), " slice thickness:", ok.sz_ED.min(), ok.sz_ED.median(), ok.sz_ED.max())
    P("median ED volume mL labels 1,2,3:", [round(ok[f"v{l}_ED"].median(), 1) for l in (1, 2, 3)], " ES:", [round(ok[f"v{l}_ES"].median(), 1) for l in (1, 2, 3)])
    P("sanity bounds (1,3 in 60-250; 2 in 60-200):", all(60 <= ok[f"v{l}_ED"].median() <= 250 for l in (1, 3)) and 60 <= ok.v2_ED.median() <= 200)
    P("labelled slices (ED) median:", ok.nz_ED.median())
    P("per-disease median ED volume (1,2,3):"); P(ok.groupby("DISEASE")[["v1_ED", "v2_ED", "v3_ED"]].median().round(1).to_string())
    P(f"enclosure by myocardium: label1 {ok.cov_lv_ED.median():.2f} label3 {ok.cov_rv_ED.median():.2f}; label1 more enclosed in {(ok.cov_lv_ED > ok.cov_rv_ED).sum()}/{len(ok)}")
    P(f"LV->RV direction cosine to ACDC: median {ok.cos_ED.median():+.2f}, >0.7: {(ok.cos_ED > 0.7).mean():.2f}, <-0.7: {(ok.cos_ED < -0.7).mean():.2f}")
    bad = ok[(ok.labels_ED != "0,1,2,3") | (ok.labels_ES != "0,1,2,3") | (~ok.shape_ok_ED.astype(bool)) | (~ok.shape_ok_ES.astype(bool))]
    P("subjects failing integrity (label set != 0,1,2,3 at ED or ES, or geometry):", len(bad), bad.sid.tolist()[:20])
    open(f"{SA}/integrity_summary.txt", "w").write("\n".join(lines))
    confirmed = (ok.cov_lv_ED > ok.cov_rv_ED).mean() > 0.95 and ok.cov_lv_ED.median() > 0.9 and ok.cov_rv_ED.median() < 0.6
    P("LABEL CONVENTION 1=LV, 3=RV confirmed by the data:", confirmed)
    if not confirmed:
        raise SystemExit("convention not confirmed: stop, do not convert")
    good = ok[~ok.sid.isin(bad.sid)]
    os.makedirs(f"{OUT}/imagesTs", exist_ok=True); os.makedirs(f"{OUT}/labelsTs", exist_ok=True)
    with Pool(12) as p:
        rows = [r for rs in p.map(conv, [(s, "") for s in good.sid]) for r in rs]
    m = pd.DataFrame(rows).merge(info.assign(code=lambda x: "M2S" + x.sid)[["code", "DISEASE", "VENDOR", "SCANNER", "FIELD"]], on="code")
    m["RVdisease"] = m.DISEASE.isin(["ARR", "FALL", "CIA", "RV", "TRI"])
    m.to_csv(f"{OUT}/manifest.csv", index=False)
    P(f"converted {len(m)} volumes, {m.code.nunique()} subjects; RV-disease subjects {m[m.RVdisease].code.nunique()}")
    open(f"{SA}/integrity_summary.txt", "w").write("\n".join(lines))
