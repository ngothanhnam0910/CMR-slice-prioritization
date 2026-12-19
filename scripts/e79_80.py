"""E79 / E80 (docs/PREREGISTRATION_LOG.md 'E79 / E80'): E79 omitted RV slices on G1-G5 (why the omission term adds nothing on G1);
E80 argmax vs 0.5 threshold in Eq. 1 (share of predicted RV pixels with p_RV <= 0.5; ep_omit with the argmax-consistent u'_s).
usage: OMP_NUM_THREADS=1 python scripts/e79_80.py -> qc/e79_80.txt, qc/e79_80_rows.csv"""
import os, sys, json, pickle
import numpy as np, pandas as pd, SimpleITK as sitk
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = [sys.argv[0], "test"]
import review_budget24 as rb
SA = rb.SA
G = {"test": "G1", "mxT": "G1", "m1": "G2", "mxF1": "G2", "m2A": "G3", "mxA": "G3", "m2B": "G3", "mxB": "G3", "e52m1": "G4", "e52m2": "G5"}
rho = {int(k): v for k, v in json.load(open(rb.RHO)).items()}
_vol = rb.vol

def vol2(args):
    d = _vol(args)
    case, sdir, gt, keep_gt = args
    img = sitk.ReadImage(f"{gt}/{case}.nii.gz"); sx, sy, sz = img.GetSpacing(); g = sitk.GetArrayFromImage(img); a = sx * sy
    sm = np.load(sdir + case + ".npz")["softmax"].astype(np.float32)
    if sm.shape[1:] != g.shape:
        bb = pickle.load(open(sdir + case + ".pkl", "rb"))["crop_bbox"]
        full = np.zeros((sm.shape[0],) + g.shape, np.float32); full[0] = 1.0
        full[(slice(None),) + tuple(slice(lo, hi) for lo, hi in bb)] = sm; sm = full
    Z = len(g); pred = sm.argmax(0) == rb.CLS; p = sm[rb.CLS]
    low = pred & (p <= 0.5); mn = np.minimum(p, 1 - p)
    d["npred"] = pred.reshape(Z, -1).sum(1); d["nlow"] = low.reshape(Z, -1).sum(1)
    d["ue_low"] = np.where(low, mn, 0).reshape(Z, -1).sum(1) * a
    d["ue_am"] = np.where(pred, 1 - p, p).reshape(Z, -1).sum(1) * a
    assert np.allclose(d["ue"], mn.reshape(Z, -1).sum(1) * a, rtol=1e-4, atol=1e-3)
    return d
rb.vol = vol2

def basal_dist(Pd, key="ga"):
    a = Pd["ED"][key]; Z = len(a); first = a[: Z // 2].sum() >= a[Z - Z // 2:].sum()
    return {ph: (np.arange(len(Pd[ph]["pa"])) if first else np.arange(len(Pd[ph]["pa"]))[::-1]).astype(float) for ph in Pd}

rows = []
for mode, g in G.items():
    rb.MODE = mode; V, pats = rb.load_all(rb.cfg())
    for m in V:
        for pt in pats:
            VP = V[m][pt]; T = rb.patient(VP, rho)
            if T is None: continue
            Pd, items = T["Pd"], T["items"]
            VA = {ph: dict(VP[ph], ue=VP[ph]["ue_am"]) for ph in ("ED", "ES")}
            TA = rb.patient(VA, rho)
            V0 = {ph: Pd[ph]["pa"].sum() * Pd[ph]["sz"] / 1000.0 for ph in Pd}
            w = {"ED": 100 * V0["ES"] / V0["ED"] ** 2, "ES": 100 / V0["ED"]}
            imp = np.array([w[ph] * abs(Pd[ph]["ga"][z] - Pd[ph]["pa"][z]) * Pd[ph]["sz"] / 1000.0 for ph, z in items])
            om = np.array([Pd[ph]["ga"][z] > 0 and Pd[ph]["pa"][z] == 0 for ph, z in items])
            cand = np.concatenate([VP[ph]["cand"][VP[ph]["keep"]] for ph in ("ED", "ES")])
            bd = basal_dist(Pd); Zp = {ph: len(Pd[ph]["pa"]) for ph in Pd}
            pos = []
            for i in np.where(om)[0]:
                ph, z = items[i]; dd = bd[ph][z]
                pos.append("base" if dd <= 1 else ("apex" if dd / max(Zp[ph] - 1, 1) >= 2 / 3 else "mid"))
            r = dict(group=g, mode=mode, model=m, patient=str(pt), cl=f"{g}:{pt}", has_om=bool(om.any()), n_om=int(om.sum()),
                     om_vol=float(sum(Pd[ph]["ga"][z] * Pd[ph]["sz"] / 1000.0 for (ph, z), o in zip(items, om) if o)),
                     om_rel=float(imp[om].max() / imp.max()) if om.any() and imp.max() > 0 else np.nan,
                     om_top=bool(om.any() and om[np.argmax(imp)]),
                     n_base=pos.count("base"), n_mid=pos.count("mid"), n_apex=pos.count("apex"),
                     n_cand=int(cand.sum()), n_cand_om=int((cand & om).sum()),
                     npred=int(sum(VP[ph]["npred"][VP[ph]["keep"]].sum() for ph in ("ED", "ES"))),
                     nlow=int(sum(VP[ph]["nlow"][VP[ph]["keep"]].sum() for ph in ("ED", "ES"))),
                     ue=float(T["sc"]["ue"].sum()), ue_low=float(sum((VP[ph]["ue_low"][VP[ph]["keep"]] * VP[ph]["sz"] / 1000).sum() for ph in ("ED", "ES"))))
            for name, s in (("ep", T["sc"]["ep"]), ("ep_omit", T["sc"]["ep_omit"]), ("ep_omit_am", TA["sc"]["ep_omit"])):
                o = np.argsort(-s, kind="stable")
                for k in (1, 3): r[f"{name}_k{k}"] = rb.ef_err(Pd, {items[i] for i in o[:k]})
            rows.append(r)
    print(mode, "done", flush=True)

D = pd.DataFrame(rows); D.to_csv(SA + "e79_80_rows.csv", index=False)
chk = pd.read_csv(SA + "e71_rows.csv"); chk["patient"] = chk.patient.astype(str)
M = D.merge(chk[["mode", "model", "patient", "ep_omit_k3", "ep_k3"]], on=["mode", "model", "patient"], suffixes=("", "_e71"))
assert len(M) == len(D) == len(chk) and np.allclose(M.ep_omit_k3, M.ep_omit_k3_e71) and np.allclose(M.ep_k3, M.ep_k3_e71)
out = open(SA + "e79_80.txt", "w")
def P(*a): print(*a); print(*a, file=out, flush=True)
rng = np.random.default_rng(79)
def cboot(x, a, b, n=2000):
    d = (x[a] - x[b]).groupby(x.cl).agg(["sum", "count"]); s, c = d["sum"].values, d["count"].values
    bs = np.array([(lambda i: s[i].sum() / c[i].sum())(rng.integers(0, len(s), len(s))) for _ in range(n)])
    return s.sum() / c.sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
f = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f},{t[2]:+.2f}]"
P(f"E79/E80: {len(D)} rows (reproduces E71 ep and ep_omit at k=3)")
P("\n== E79 omitted RV slices")
for g, x in D.groupby("group"):
    y = x[x.has_om]; nb, nm, na = y.n_base.sum(), y.n_mid.sum(), y.n_apex.sum(); tot = nb + nm + na
    P(f"{g}: rows {len(x)}, with omitted slice {len(y)} ({len(y)/len(x):.1%}); omitted volume per such row median {y.om_vol.median():.2f} mL (IQR {y.om_vol.quantile(.25):.2f}-{y.om_vol.quantile(.75):.2f}); "
      f"omitted slice is the largest-impact slice in {y.om_top.mean():.1%} of such rows; impact rel. to largest median {y.om_rel.median():.2f}; "
      f"position base {nb/tot:.0%} mid {nm/tot:.0%} apex {na/tot:.0%}; candidates {x.n_cand.sum()}, precision {x.n_cand_om.sum()/max(x.n_cand.sum(),1):.1%}, recall {y.n_cand_om.sum()/max(y.n_om.sum(),1):.1%}")
    P(f"    ep - ep_omit k=3: rows with omitted {f(cboot(y, 'ep_k3', 'ep_omit_k3'))} (means {y.ep_k3.mean():.2f} vs {y.ep_omit_k3.mean():.2f}); "
      f"without {f(cboot(x[~x.has_om], 'ep_k3', 'ep_omit_k3'))}")
P("\n== E80 argmax vs 0.5 threshold")
for g, x in D.groupby("group"):
    P(f"{g}: predicted RV pixels with p_RV <= 0.5: {x.nlow.sum()/x.npred.sum():.2%}; share of u_s mass on them {x.ue_low.sum()/x.ue.sum():.2%}")
    for k in (1, 3): P(f"    k={k}: ep_omit {x[f'ep_omit_k{k}'].mean():.2f}, with u'_s {x[f'ep_omit_am_k{k}'].mean():.2f}; u'_s - u_s {f(cboot(x, f'ep_omit_am_k{k}', f'ep_omit_k{k}'))}")
gm = D.groupby("group")[["ep_omit_k3", "ep_omit_am_k3", "ep_omit_k1", "ep_omit_am_k1"]].mean()
P(f"mean over groups: k=3 {gm.ep_omit_k3.mean():.2f} vs {gm.ep_omit_am_k3.mean():.2f}; k=1 {gm.ep_omit_k1.mean():.2f} vs {gm.ep_omit_am_k1.mean():.2f}")
d3 = (gm.ep_omit_am_k3 - gm.ep_omit_k3).abs().max()
P(f"criterion |mean diff| <= 0.05 at k=3 in every group: max {d3:.3f} -> {'MET' if d3 <= 0.05 else 'NOT MET'}")
