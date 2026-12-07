"""E66 (docs/PREREGISTRATION_LOG.md 'E66'): does the softmax give the sign of each slice's RV area error? Diagnostic only.
usage: OMP_NUM_THREADS=1 python scripts/e66.py -> qc/e66_slices.csv, qc/e66_patients.csv, qc/e66.txt"""
import os, sys, json, pickle
import numpy as np, pandas as pd, SimpleITK as sitk
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = [sys.argv[0], "test"]
import review_budget24 as rb
SA = rb.SA
G = {"test": "G1", "mxT": "G1", "m1": "G2", "mxF1": "G2", "m2A": "G3", "mxA": "G3", "m2B": "G3", "mxB": "G3", "e52m1": "G4", "e52m2": "G5"}
rho = {int(k): v for k, v in json.load(open(rb.RHO)).items()}
_orig_vol = rb.vol


def vol_soft(args):
    """review_budget24.vol plus the soft RV area per slice (sum of the RV probability x pixel area)"""
    out = _orig_vol(args)
    case, sdir, gt, keep_gt = args
    img = sitk.ReadImage(f"{gt}/{case}.nii.gz"); sx, sy, _ = img.GetSpacing(); shape = sitk.GetArrayFromImage(img).shape
    p = np.load(sdir + case + ".npz")["softmax"][rb.CLS].astype(np.float32)
    if p.shape != shape:
        bb = pickle.load(open(sdir + case + ".pkl", "rb"))["crop_bbox"]
        full = np.zeros(shape, np.float32); full[tuple(slice(lo, hi) for lo, hi in bb)] = p; p = full
    out["sa"] = p.reshape(len(p), -1).sum(1) * sx * sy
    return out


rb.vol = vol_soft
S, Pt = [], []
for mode in G:
    rb.MODE = mode; c = rb.cfg(); V, pats = rb.load_all(c)
    for m in V:
        for pt in pats:
            T = rb.patient(V[m][pt], rho)
            if T is None: continue
            Pd, items = T["Pd"], T["items"]
            pick = set(np.argsort(-T["sc"]["ep_omit"], kind="stable")[:3])
            sa = {ph: V[m][pt][ph]["sa"][V[m][pt][ph]["keep"]] for ph in ("ED", "ES")}
            for i, (ph, z) in enumerate(items):
                pa, ga, s_ = Pd[ph]["pa"][z], Pd[ph]["ga"][z], sa[ph][z]
                S.append(dict(group=G[mode], mode=mode, model=m, patient=str(pt), phase=ph, z=z, pa=pa, ga=ga, sa=s_, th=Pd[ph]["sz"], picked=i in pick))
            vol = lambda key, ph, arr=None: (arr if arr is not None else Pd[ph][key]).sum() * Pd[ph]["sz"] / 1000
            hard = rb.ef(vol("pa", "ED"), vol("pa", "ES")); ref = rb.ef(vol("ga", "ED"), vol("ga", "ES")); soft = rb.ef(vol(None, "ED", sa["ED"]), vol(None, "ES", sa["ES"]))
            Pt.append(dict(group=G[mode], mode=mode, model=m, patient=str(pt), d_ef=ref - hard, s_ef=soft - hard))
    print(mode, "done", flush=True)

S = pd.DataFrame(S); Pt = pd.DataFrame(Pt); S.to_csv(SA + "e66_slices.csv", index=False); Pt.to_csv(SA + "e66_patients.csv", index=False)
S["d"] = S.ga - S.pa; S["s"] = S.sa - S.pa; S["dml"] = S.d.abs() * S.th / 1000
out = open(SA + "e66.txt", "w")
def P(*a): print(*a); print(*a, file=out, flush=True)
rel = S[(S.pa > 0) & (S.dml >= 0.5)]
P(f"E66: {len(S)} slices, {len(rel)} relevant (pa > 0, |error| >= 0.5 mL); omitted slices (pa = 0, ga > 0): {int(((S.pa == 0) & (S.ga > 0)).sum())}")
P(f"true sign among relevant slices: under-segmented (ga > pa) {(rel.d > 0).mean() * 100:.1f}%")
ok = 0
P("\n== slice level: sign agreement (relevant slices) | among ep_omit's 3 picks | Spearman(s_hat, d)")
for g, x in rel.groupby("group"):
    a = (np.sign(x.s) == np.sign(x.d)).mean(); xp = x[x.picked]; ap = (np.sign(xp.s) == np.sign(xp.d)).mean()
    ok += a >= 0.75
    P(f"  {g}: {a * 100:5.1f}% (n {len(x)}) | picks {ap * 100:5.1f}% (n {len(xp)}) | rho {spearmanr(x.s, x.d)[0]:+.2f}"
      f" | agreement when truly under {(np.sign(x.s) == np.sign(x.d))[x.d > 0].mean() * 100:.1f}%, truly over {(np.sign(x.s) == np.sign(x.d))[x.d < 0].mean() * 100:.1f}%")
a_all = (np.sign(rel.s) == np.sign(rel.d)).mean()
P(f"  all: {a_all * 100:.1f}%; |s_hat| / |d| median {np.median(rel.s.abs() / rel.d.abs()):.2f}")
P("\n== patient level (|EF error| >= 1): sign agreement and Spearman of EF(soft) - EF(hard) vs EF(ref) - EF(hard)")
pr = Pt[Pt.d_ef.abs() >= 1]; pok = []
for g, x in pr.groupby("group"):
    a = (np.sign(x.s_ef) == np.sign(x.d_ef)).mean(); pok.append(a)
    P(f"  {g}: {a * 100:5.1f}% (n {len(x)}) | rho {spearmanr(x.s_ef, x.d_ef)[0]:+.2f} | |s|/|d| median {np.median(x.s_ef.abs() / x.d_ef.abs()):.2f}")
verdict = "sign usable" if ok >= 4 else ("weak" if (rel.groupby("group").apply(lambda x: (np.sign(x.s) == np.sign(x.d)).mean()) >= 0.60).sum() >= 4 else "not usable")
P(f"\nE66 verdict (slice level): >= 75% in {ok}/5 groups -> {verdict}; patient level >= 75% in {sum(a >= 0.75 for a in pok)}/5 groups")
