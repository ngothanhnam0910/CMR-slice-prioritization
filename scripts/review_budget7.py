"""E23 (criteria in docs/PREREGISTRATION_LOG.md 'E23'): omission-aware review score.
usage: OMP_NUM_THREADS=1 PYTHONPATH=. python scripts/review_budget7.py dev | m1 | m2A | m2B"""
import os, sys, json
from multiprocessing import Pool
import numpy as np, pandas as pd, SimpleITK as sitk

ND = "@NNUNET_DATA@/"
SA = "@OUT_DIR@/qc/"
R = ND + "results/nnUNet/"; T = "nnUNetTrainerV2_MLflow_250epochs__nnUNetPlansv2.1"
KS = [1, 2, 3, 4, 5, 6, 8]
MODE = sys.argv[1]
SM_TAGS = {"A1": "def2d_s1", "A2": "3d_s1", "S1": "S1", "S2": "S2", "S3": "S3"}


def cfg():
    if MODE == "dev":
        return dict(models={"A1": [f"{R}2d/Task027_ACDC/{T}/fold_{f}/validation_raw/" for f in range(5)],
                            "A2": [f"{R}3d_fullres/Task027_ACDC/{T}/fold_{f}/validation_raw/" for f in range(5)]},
                    gt=ND + "raw/nnUNet_raw_data/Task027_ACDC/labelsTr", keep_gt=False, manifest=None)
    if MODE == "m1":
        return dict(models={m: [f"{ND}pred_mnms/{t}_npz/"] for m, t in SM_TAGS.items()}, gt="@MNMS1_DIR@/nnunet/labelsTs",
                    keep_gt=True, manifest="@MNMS1_DIR@/nnunet/manifest.csv")
    v = MODE[-1]
    d = "nnunet" if v == "A" else "nnunet_B"
    return dict(models={m: [f"{ND}pred_mnms2/{v}_{t}_npz/"] for m, t in SM_TAGS.items()}, gt=f"@MNMS2_DIR@/{d}/labelsTs",
                keep_gt=True, manifest=f"@MNMS2_DIR@/{d}/manifest.csv")


def vol(args):
    case, sdir, gt, keep_gt = args
    sm = np.load(sdir + case + ".npz")["softmax"].astype(np.float32)
    img = sitk.ReadImage(f"{gt}/{case}.nii.gz")
    sx, sy, sz = img.GetSpacing(); g = sitk.GetArrayFromImage(img); a = sx * sy
    pred = sm.argmax(0); Z = len(pred)
    rv = pred == 1
    pa = rv.reshape(Z, -1).sum(1) * a
    lvm = ((pred == 2) | (pred == 3)).reshape(Z, -1).any(1)
    p = sm[1]
    ue = np.minimum(p, 1 - p).reshape(Z, -1).sum(1) * a
    conf = np.array([1.0 - float(sm[:, z].max(0)[rv[z]].mean()) if rv[z].any() else 1.0 for z in range(Z)])
    ga = (g == 1).reshape(Z, -1).sum(1) * a
    keep = (g > 0).any((1, 2)) if keep_gt else np.ones(Z, bool)
    nb = np.zeros(Z); nn = np.zeros(Z, int)
    for z in range(Z):
        v = [pa[k] for k in (z - 1, z + 1) if 0 <= k < Z and pa[k] > 0]
        nn[z] = len(v); nb[z] = np.mean(v) if v else 0.0
    cand = (pa == 0) & lvm & (nn >= 1)
    return dict(case=case, sz=sz, keep=keep, pa=pa, ga=ga, ue=ue, conf=conf, lvm=lvm, nn=nn, nb=nb, cand=cand)


def fit(vols_by_patient, pats):
    num, den = {1: 0.0, 2: 0.0}, {1: 0.0, 2: 0.0}
    for pt in pats:
        for ph in ("ED", "ES"):
            for m in vols_by_patient:
                v = vols_by_patient[m][pt][ph]
                for n in (1, 2):
                    s = v["cand"] & (v["nn"] == n) & v["keep"]
                    num[n] += v["ga"][s].sum(); den[n] += v["nb"][s].sum()
    return {n: (num[n] / den[n] if den[n] > 0 else 0.0) for n in (1, 2)}


def ef(ed, es): return 100 * (ed - es) / max(ed, 1e-6)


def err(P, fixed):
    v, g = {}, {}
    for ph, d in P.items():
        arr = d["pa"].copy()
        for (p2, z) in fixed:
            if p2 == ph: arr[z] = d["ga"][z]
        v[ph] = arr.sum() * d["sz"] / 1000.0; g[ph] = d["ga"].sum() * d["sz"] / 1000.0
    return abs(ef(v["ED"], v["ES"]) - ef(g["ED"], g["ES"]))


def analyse(vs, rho):
    P = {}
    for ph, v in vs.items():
        k = v["keep"]
        o = np.where(v["cand"], np.array([rho.get(int(n), 0.0) for n in v["nn"]]) * v["nb"], 0.0)
        P[ph] = dict(sz=v["sz"], pa=v["pa"][k], ga=v["ga"][k], conf=v["conf"][k], ue=v["ue"][k], ueo=np.maximum(v["ue"], o)[k], empty=(v["pa"][k] == 0))
    ved, ves = (P[ph]["pa"].sum() * P[ph]["sz"] / 1000.0 for ph in ("ED", "ES"))
    if ved < 1.0: return None
    w = {"ED": 100 * ves / ved ** 2, "ES": 100 / ved}
    items = [(ph, z) for ph, d in P.items() for z in range(len(d["pa"]))]
    sc = {"conf": np.array([P[ph]["conf"][z] for ph, z in items]), "confarea": np.array([P[ph]["conf"][z] * P[ph]["pa"][z] for ph, z in items]),
          "ep": np.array([w[ph] * P[ph]["ue"][z] * P[ph]["sz"] / 1000.0 for ph, z in items]),
          "ep_omit": np.array([w[ph] * P[ph]["ueo"][z] * P[ph]["sz"] / 1000.0 for ph, z in items])}
    out = {"none": [err(P, set())] * len(KS)}
    emp = np.array([P[ph]["empty"][z] for ph, z in items])
    for r, s in sc.items():
        order = np.argsort(-s, kind="stable")
        out[r] = [err(P, {items[i] for i in order[:k]}) for k in KS]
        if r in ("conf", "ep_omit", "ep"): out[r + "_emp5"] = [emp[order[:5]].mean()]
    return out


def boot(d, rng, n=2000):
    b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


if __name__ == "__main__":
    c = cfg(); rng = np.random.default_rng(7)
    out = open(f"{SA}review_budget7_{MODE}.txt", "w")
    def P(*a): print(*a); print(*a, file=out)
    # patient/phase map
    if MODE == "dev":
        cs = pd.read_csv("@OUT_DIR@/nnunet_2d_oof/cases.csv").drop_duplicates("case").set_index("case")
        pmap = {k: (r["patient"], r["phase"]) for k, r in cs.iterrows()}
    else:
        mf = pd.read_csv(c["manifest"]); pmap = {r.case: (r.code, r.phase) for r in mf.itertuples()}
    V = {}
    for m, dirs in c["models"].items():
        jobs = [(f[:-4], d, c["gt"], c["keep_gt"]) for d in dirs for f in sorted(os.listdir(d)) if f.endswith(".npz")]
        with Pool(12) as p: vs = p.map(vol, jobs)
        V[m] = {}
        for v in vs:
            pt, ph = pmap[v["case"]]; V[m].setdefault(pt, {})[ph] = v
    pats = sorted(p for p in V[next(iter(V))] if set(V[next(iter(V))][p]) == {"ED", "ES"})
    if MODE == "dev":
        rho_all = fit(V, pats); json.dump({str(k): v for k, v in rho_all.items()}, open(f"{SA}review_budget7_rho.json", "w"))
        P(f"development pool: {len(pats)} patients; frozen constants rho_1 = {rho_all[1]:.3f}, rho_2 = {rho_all[2]:.3f} (ratio of sums GT RV area / neighbour RV area over empty slices with LV/Myo predicted and nn neighbours)")
        folds = {p: i % 5 for i, p in enumerate(pats)}
        rho_f = {f: fit(V, [p for p in pats if folds[p] != f]) for f in range(5)}
        P("cross-fitted constants per fold:", {f: {k: round(v, 3) for k, v in r.items()} for f, r in rho_f.items()})
    else:
        rho_all = {int(k): v for k, v in json.load(open(f"{SA}review_budget7_rho.json")).items()}
        P(f"{MODE}: {len(pats)} subjects; frozen constants {rho_all}")
    res = {}
    for m in V:
        rr = {}
        for pt in pats:
            rho = rho_all if MODE != "dev" else rho_f[folds[pt]]
            o = analyse({ph: V[m][pt][ph] for ph in ("ED", "ES")}, rho)
            if o is None: continue
            for r, v in o.items(): rr.setdefault(r, []).append(v)
        res[m] = {r: np.array(v) for r, v in rr.items()}
    for m in V:
        r = res[m]
        P(f"\n== {m} (n={len(r['ep'])})\nk            " + "  ".join(f"{k:5d}" for k in KS))
        for nm in ("none", "conf", "confarea", "ep", "ep_omit"):
            P(f"{nm:10s}   " + "  ".join(f"{x:5.2f}" for x in r[nm].mean(0)))
        for a, b in (("ep_omit", "ep"), ("ep_omit", "conf"), ("ep_omit", "confarea")):
            s = []
            for i, k in enumerate(KS):
                if k in (1, 2, 3, 5, 8):
                    pt_, lo, hi = boot(r[a][:, i] - r[b][:, i], rng); s.append(f"k={k} {pt_:+.2f} [{lo:+.2f},{hi:+.2f}]")
            P(f"  {a} - {b:8s}: " + "  ".join(s))
        P(f"  share of the 5 reviewed slices that are empty predictions: conf {r['conf_emp5'].mean():.2f}, ep {r['ep_emp5'].mean():.2f}, ep_omit {r['ep_omit_emp5'].mean():.2f}")
    if MODE != "dev":
        i5, i8, i3 = KS.index(5), KS.index(8), KS.index(3)
        ok5 = all(boot(res[m]["ep_omit"][:, i] - res[m]["conf"][:, i], rng)[1] <= 0 for m in V for i in (i5, i8))
        nb3 = sum(boot(res[m]["ep_omit"][:, i3] - res[m]["confarea"][:, i3], rng)[2] < 0 for m in V)
        nw3 = sum(boot(res[m]["ep_omit"][:, i3] - res[m]["ep"][:, i3], rng)[1] > 0 for m in V)
        P(f"\nO1 (k=5 and k=8 not significantly worse than confidence, all 5 models): {ok5}")
        P(f"O2 (k=3: ep_omit < confarea with CI excl. 0 in {nb3}/5 models [need >=4]; ep_omit significantly worse than ep in {nw3}/5 models [need 0]): {nb3 >= 4 and nw3 == 0}")
    pd.DataFrame({f"{m}_{r}_k{k}": pd.Series(res[m][r][:, i]) for m in res for r in ("conf", "confarea", "ep", "ep_omit") for i, k in enumerate(KS)}).to_csv(f"{SA}review_budget7_{MODE}_perpatient.csv", index=False)
