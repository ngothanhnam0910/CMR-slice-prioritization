"""E62 (docs/PREREGISTRATION_LOG.md 'E62-E64'): segmentation quality (3D Dice / HD95 per structure and phase) for every model of the
review-budget analysis, pre-review clinical errors per model, and Holm over the post-review RV EDV / ESV comparisons.
usage: OMP_NUM_THREADS=1 PYTHONPATH=@CODE_DIR@ python scripts/e62.py [compute|report]
  compute -> qc/e62_seg.csv   (one row per mode x model x case x structure)
  report  -> qc/e62.txt, qc/e62_table_main.csv, qc/e62_table_supp.csv"""
import os, sys, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd, SimpleITK as sitk
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
STEP = sys.argv[1] if len(sys.argv) > 1 else "report"
sys.argv = [sys.argv[0], "test"]
import review_budget24 as rb
from segeval.metrics import dice, surface_metrics
SA = rb.SA
MODES = ["test", "mxT", "m1", "mxF1", "m2A", "m2B", "mxA", "mxB", "e52m1", "e52m2", "e61m1", "e61m2"]
G = {"test": "G1", "mxT": "G1", "m1": "G2", "mxF1": "G2", "m2A": "G3", "mxA": "G3", "m2B": "G3", "mxB": "G3", "e52m1": "G4", "e52m2": "G5", "e61m1": "G6", "e61m2": "G7"}
DS = {"G1": "ACDC", "G2": "M&Ms-1", "G3": "M&Ms-2", "G4": "M&Ms-1", "G5": "M&Ms-2", "G6": "M&Ms-1", "G7": "M&Ms-2"}
SRC = {"G1": "ACDC-trained", "G2": "ACDC-trained", "G3": "ACDC-trained", "G4": "target-trained", "G5": "target-trained", "G6": "target-trained (repeat runs)", "G7": "target-trained (repeat runs)"}
STRUCT = {1: "RV", 2: "MYO", 3: "LV"}


def job(args):
    mode, model, case, sdir, gt, keep_gt = args
    img = sitk.ReadImage(f"{gt}/{case}.nii.gz"); sx, sy, sz = img.GetSpacing(); g = sitk.GetArrayFromImage(img)
    sm = np.load(sdir + case + ".npz")["softmax"]
    if sm.shape[1:] != g.shape:  # same crop handling as review_budget24.vol
        bb = pickle.load(open(sdir + case + ".pkl", "rb"))["crop_bbox"]
        full = np.zeros((sm.shape[0],) + g.shape, np.float32); full[0] = 1.0
        full[(slice(None),) + tuple(slice(lo, hi) for lo, hi in bb)] = sm; sm = full
    pred_all, g_all = sm.argmax(0), g
    keep = (g > 0).any((1, 2)) if keep_gt else np.ones(len(g), bool)
    pred, g = pred_all[keep], g_all[keep]
    out = []
    for c, name in STRUCT.items():
        a, b = pred == c, g == c
        hd, assd = surface_metrics(a, b, (sz, sy, sx))
        # E69: also the whole volume (challenge convention: every slice of the stack, unlabelled slices count as background)
        aa, ba = pred_all == c, g_all == c
        hd_all = hd if keep.all() else surface_metrics(aa, ba, (sz, sy, sx))[0]
        out.append(dict(mode=mode, model=model, case=case, struct=name, dice=dice(a, b), hd95=hd, pred_empty=not a.any(), ref_empty=not b.any(),
                        dice_all=dice(aa, ba), hd95_all=hd_all,
                        n_slices=int(keep.sum()), ref_ml=b.sum() * sx * sy * sz / 1000, pred_ml=a.sum() * sx * sy * sz / 1000))
    # label sanity (reference): MYO touches LV in slices containing both
    both = [z for z in range(len(g)) if (g[z] == 2).any() and (g[z] == 3).any()]
    adj = np.mean([(ndi.binary_dilation(g[z] == 3, iterations=2) & (g[z] == 2)).any() for z in both]) if both else np.nan
    for o in out: o["ref_myo_lv_adjacent"] = adj
    return out


def compute():
    jobs = []
    for mode in MODES:
        rb.MODE = mode; c = rb.cfg()
        for m, dirs in c["models"].items():
            jobs += [(mode, m, f[:-4], d, c["gt"], c["keep_gt"]) for d in dirs for f in sorted(os.listdir(d)) if f.endswith(".npz")]
    print(len(jobs), "volumes", flush=True)
    rows = []
    with Pool(32) as p:
        for i, r in enumerate(p.imap_unordered(job, jobs, chunksize=4)):
            rows += r
            if i % 1000 == 0: print(i, flush=True)
    pd.DataFrame(rows).to_csv(f"{SA}e62_seg.csv", index=False)


def phase_map():
    """case -> (patient, phase) for every mode"""
    pm = {}
    for mode in MODES:
        rb.MODE = mode; c = rb.cfg()
        if mode in ("test", "mxT"):
            cs = pd.read_csv("@OUT_DIR@/ftest_def2d_s1_npz_test/cases.csv").drop_duplicates("case")
            pm[mode] = {r.case: (str(r.patient), r.phase) for r in cs.itertuples()}
        else:
            mf = pd.read_csv(c["manifest"]); pm[mode] = {r.case: (str(r.code), r.phase) for r in mf.itertuples()}
    return pm


def desc(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0: return "n/a"
    return f"{x.mean():.3f} +- {x.std(ddof=1):.3f} | {np.median(x):.3f} [{np.percentile(x, 25):.3f}, {np.percentile(x, 75):.3f}]"


def cboot(x, a, b, rng, n=2000):
    d = (x[a] - x[b]).groupby(x.cl).agg(["sum", "count"]); s, c = d["sum"].values, d["count"].values
    bs = np.array([(lambda i: s[i].sum() / c[i].sum())(rng.integers(0, len(s), len(s))) for _ in range(n)])
    pt = s.sum() / c.sum(); p = min(1.0, 2 * min((bs >= 0).mean(), (bs <= 0).mean()) + 1 / n)
    return pt, np.percentile(bs, 2.5), np.percentile(bs, 97.5), p


def report():
    S = pd.read_csv(f"{SA}e62_seg.csv"); pm = phase_map()
    S["patient"] = [pm[m][c][0] for m, c in zip(S["mode"], S["case"])]; S["phase"] = [pm[m][c][1] for m, c in zip(S["mode"], S["case"])]
    S["group"] = S["mode"].map(G); S["dataset"] = S.group.map(DS); S["source"] = S.group.map(SRC)
    S.to_csv(f"{SA}e62_seg.csv", index=False)
    out = open(f"{SA}e62.txt", "w")
    def P(*a): print(*a); print(*a, file=out, flush=True)
    P(f"E62: {len(S)} rows, {S.groupby(['mode', 'model', 'case']).ngroups} volumes, modes {sorted(S['mode'].unique())}")
    P("label sanity: reference MYO adjacent to LV in slices with both, mean per volume:", f"{S.drop_duplicates(['mode', 'case']).ref_myo_lv_adjacent.mean():.4f}",
      "min", f"{S.drop_duplicates(['mode', 'case']).ref_myo_lv_adjacent.min():.3f}")
    P("reference empty (struct absent in reference):", S[S.ref_empty].groupby("struct").size().to_dict())
    P("predicted empty with non-empty reference (HD95 = NaN, Dice = 0):", S[S.pred_empty & ~S.ref_empty].groupby(["mode", "model", "struct"]).size().to_dict())
    # E62a main table: dataset x source, ED+ES pooled, orientation B (m2B, mxB) excluded; per-patient value = mean of ED and ES
    main = S[~S["mode"].isin(["m2B", "mxB"])]
    pp = main.groupby(["dataset", "source", "mode", "model", "patient", "struct"])[["dice", "hd95", "dice_all", "hd95_all"]].mean().reset_index()
    P("\n== E62a main table: 3D Dice / HD95 (mm), per patient mean of ED and ES; mean +- SD | median [IQR]; M&Ms-2 orientation A only")
    rows = []
    for (ds, src), x in pp.groupby(["dataset", "source"], sort=False):
        r = dict(dataset=ds, source=src, models=",".join(sorted(x.model.unique())), n_pat=x.patient.nunique(), n_rows=len(x[x.struct == "RV"]))
        P(f"\n{ds} / {src}  models {r['models']}  patients {r['n_pat']}  model x patient rows {r['n_rows']}")
        for st in ("RV", "MYO", "LV"):
            y = x[x.struct == st]
            P(f"  {st:3s} Dice {desc(y.dice)}   HD95 {desc(y.hd95)}   | whole volume: Dice {desc(y.dice_all)}   HD95 {desc(y.hd95_all)}")
            r[f"{st}_dice"] = f"{y.dice.mean():.3f} ± {y.dice.std(ddof=1):.3f}"; r[f"{st}_hd95"] = f"{y.hd95.mean():.1f} ± {y.hd95.std(ddof=1):.1f}"
            r[f"{st}_dice_all"] = f"{y.dice_all.mean():.3f} ± {y.dice_all.std(ddof=1):.3f}"; r[f"{st}_hd95_all"] = f"{y.hd95_all.mean():.1f} ± {y.hd95_all.std(ddof=1):.1f}"
        rows.append(r)
    pd.DataFrame(rows).to_csv(f"{SA}e62_table_main.csv", index=False)
    P("\n== E62a supplementary: per mode x model x phase (mean +- SD over patients; HD95 NaN count)")
    sup = []
    for (mode, m, ph), x in S.groupby(["mode", "model", "phase"]):
        r = dict(group=G[mode], dataset=DS[G[mode]], source=SRC[G[mode]], mode=mode, model=m, phase=ph, n=x.case.nunique())
        for st in ("RV", "MYO", "LV"):
            y = x[x.struct == st]
            r[f"{st}_dice"] = f"{y.dice.mean():.3f} ± {y.dice.std(ddof=1):.3f}"; r[f"{st}_hd95"] = f"{y.hd95.mean():.1f} ± {y.hd95.std(ddof=1):.1f}"; r[f"{st}_hd95_nan"] = int(y.hd95.isna().sum())
            r[f"{st}_dice_all"] = f"{y.dice_all.mean():.3f}"; r[f"{st}_hd95_all"] = f"{y.hd95_all.mean():.1f}"
        sup.append(r)
        P(f"  {G[mode]} {mode:6s} {m:7s} {ph}  n {r['n']:3d}  RV {r['RV_dice']} / {r['RV_hd95']}  MYO {r['MYO_dice']} / {r['MYO_hd95']}  LV {r['LV_dice']} / {r['LV_hd95']}  (HD95 NaN RV {r['RV_hd95_nan']})")
    pd.DataFrame(sup).to_csv(f"{SA}e62_table_supp.csv", index=False)
    # E69: whole-volume Dice of the target-trained models by vendor (challenge convention), per patient mean of ED and ES
    P("\n== E69 whole-volume Dice (challenge convention) of target-trained models by vendor, per model; ED / ES / mean")
    vend = {}
    for f_, t_ in (("@MNMS1_DIR@/nnunet/manifest.csv", "VendorName"), ("@MNMS2_DIR@/nnunet/manifest.csv", "VENDOR")):
        for r_ in pd.read_csv(f_).itertuples(): vend[r_.case] = getattr(r_, t_)
    T_ = S[S.group.isin(["G4", "G5", "G6", "G7"])].copy(); T_["vendor"] = T_.case.map(vend)
    for (g_, m, v), x in T_.groupby(["group", "model", "vendor"]):
        P(f"  {g_} {m:7s} {str(v):24s} n {x.patient.nunique():3d}  " + "  ".join(f"{st} {x[(x.struct == st) & (x.phase == 'ED')].dice_all.mean():.3f}/{x[(x.struct == st) & (x.phase == 'ES')].dice_all.mean():.3f}/{x[x.struct == st].dice_all.mean():.3f}" for st in ("RV", "MYO", "LV")))
    for (g_, m), x in T_.groupby(["group", "model"]):
        P(f"  {g_} {m:7s} ALL vendors n {x.patient.nunique():3d}  " + "  ".join(f"{st} {x[(x.struct == st) & (x.phase == 'ED')].dice_all.mean():.3f}/{x[(x.struct == st) & (x.phase == 'ES')].dice_all.mean():.3f}/{x[x.struct == st].dice_all.mean():.3f}" for st in ("RV", "MYO", "LV")))
    # E62b pre-review clinical errors
    P("\n== E62b pre-review clinical errors per model (mean +- SD | median [IQR]); EF in points, EDV / ESV in % of reference")
    pre = []
    for cls, files in (("RV", ("e59_rows.csv", "e61_rows.csv")), ("LV", ("e60_rows.csv",))):
        D = pd.concat([pd.read_csv(SA + f) for f in files])
        for (g_, mode, m), x in D.groupby(["group", "mode", "model"]):
            r = dict(struct=cls, group=g_, dataset=DS[g_], source=SRC[g_], mode=mode, model=m, n=len(x))
            for e in ("EF", "EDV", "ESV"): r[e] = f"{x[f'none_{e}'].mean():.2f} ± {x[f'none_{e}'].std(ddof=1):.2f}"; r[e + "_median"] = f"{x[f'none_{e}'].median():.2f} [{x[f'none_{e}'].quantile(.25):.2f}, {x[f'none_{e}'].quantile(.75):.2f}]"
            pre.append(r)
            P(f"  {cls} {g_} {mode:6s} {m:7s} n {len(x):3d}  EF {r['EF']} ({r['EF_median']})  EDV {r['EDV']}  ESV {r['ESV']}")
        P(f"  {cls} per group (all models pooled): " + " | ".join(f"{g_} EF {x.none_EF.mean():.2f} EDV {x.none_EDV.mean():.1f} ESV {x.none_ESV.mean():.1f}" for g_, x in D.groupby("group")))
    pd.DataFrame(pre).to_csv(f"{SA}e62_pre_review.csv", index=False)
    # E62c Holm over post-review RV EDV / ESV (30 comparisons)
    D = pd.read_csv(SA + "e59_rows.csv"); D["cl"] = D.group + ":" + D.patient.astype(str)
    rng = np.random.default_rng(62); res = []
    for g_, x in D.groupby("group"):
        for e in ("EDV", "ESV"):
            for b in ("conf_ne", "R_logit", "S_max"): res.append((g_, e, b) + cboot(x, f"ep_omit_k3_{e}", f"{b}_k3_{e}", rng))
    res.sort(key=lambda t: t[6]); m_ = len(res); run = 0
    P("\n== E62c ep_omit - baseline, RV EDV / ESV % error at k = 3, cluster bootstrap (seed 62), Holm over 30")
    for i, t in enumerate(res):
        run = max(run, min(1, (m_ - i) * t[6]))
        P(f"  {t[0]} {t[1]} vs {t[2]:8s} {t[3]:+.2f} [{t[4]:+.2f},{t[5]:+.2f}]  raw p {t[6]:.4f}  Holm p {run:.4f}  {'significant' if run < 0.05 else 'NOT significant'}")


if __name__ == "__main__":
    compute() if STEP == "compute" else report()
