"""E73 (docs/PREREGISTRATION_LOG.md 'E73'): review orders computed on the PREDICTED slice range (no reference range), G2-G5; evaluation unchanged.
usage: OMP_NUM_THREADS=1 python scripts/e73.py -> qc/e73_rows.csv, qc/e73.txt"""
import os, sys, json, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = [sys.argv[0], "test"]
import review_budget24 as rb
SA = rb.SA; KS = [1, 3]; NR = 20
G = {"m1": "G2", "mxF1": "G2", "m2A": "G3", "mxA": "G3", "m2B": "G3", "mxB": "G3", "e52m1": "G4", "e52m2": "G5"}
rho = {int(k): v for k, v in json.load(open(rb.RHO)).items()}; th = json.load(open(rb.LOGIT))
RULES = ["conf_ne", "R_logit", "S_max", "basal_first", "ue", "ep", "ep_omit"]


def vol2(args):
    """rb.vol plus the predicted range (any predicted structure) and the reference range"""
    import SimpleITK as sitk
    v = rb.vol(args); case, sdir, gt, _ = args
    g = sitk.GetArrayFromImage(sitk.ReadImage(f"{gt}/{case}.nii.gz"))
    sm = np.load(sdir + case + ".npz")["softmax"]
    if sm.shape[1:] != g.shape:
        bb = pickle.load(open(sdir + case + ".pkl", "rb"))["crop_bbox"]
        full = np.zeros((sm.shape[0],) + g.shape, np.float32); full[0] = 1.0
        full[(slice(None),) + tuple(slice(lo, hi) for lo, hi in bb)] = sm; sm = full
    v["keep_gt"] = (g > 0).any((1, 2)); v["keep_pred"] = (sm.argmax(0) > 0).any((1, 2))
    return v


def load_all2(c):
    mf = pd.read_csv(c["manifest"]); pmap = {r.case: (r.code, r.phase) for r in mf.itertuples()}; V = {}
    for m, dirs in c["models"].items():
        jobs = [(f[:-4], d, c["gt"], c["keep_gt"]) for d in dirs for f in sorted(os.listdir(d)) if f.endswith(".npz")]
        with Pool(16) as p: vs = p.map(vol2, jobs)
        V[m] = {}
        for v in vs:
            pt, ph = pmap[v["case"]]; V[m].setdefault(pt, {})[ph] = v
    pats = sorted(p for p in V[next(iter(V))] if set(V[next(iter(V))][p]) == {"ED", "ES"})
    return V, pats


def ef_eval(VP, picks, rk):
    v, g = {}, {}
    for ph in ("ED", "ES"):
        d = VP[ph]; arr = d["pa"].copy()
        for p2, z in picks:
            if p2 == ph: arr[z] = d["ga"][z]
        idx = d[rk]; v[ph] = arr[idx].sum() * d["sz"] / 1000; g[ph] = d["ga"][idx].sum() * d["sz"] / 1000
    return abs(rb.ef(v["ED"], v["ES"]) - rb.ef(g["ED"], g["ES"]))


def basal_dist(Pd):
    a = Pd["ED"]["pa"]; Z = len(a); first = a[: Z // 2].sum() >= a[Z - Z // 2:].sum()
    return {ph: (np.arange(len(Pd[ph]["pa"])) if first else np.arange(len(Pd[ph]["pa"]))[::-1]).astype(float) for ph in Pd}


rows = []
for mode, gname in (G.items() if not os.environ.get("E73_FROM_CSV") else []):
    rb.MODE = mode; c = rb.cfg(); V, pats = load_all2(c)
    S = pickle.load(open(f"{SA}e47_sander_{mode}.pkl", "rb")); rng = np.random.default_rng(73)
    for m in V:
        for pt in pats:
            VP0 = V[m][pt]
            for ph in ("ED", "ES"): VP0[ph]["keep_union"] = VP0[ph]["keep_gt"] | VP0[ph]["keep_pred"]
            r = dict(group=gname, mode=mode, model=m, patient=str(pt), none=ef_eval(VP0, set(), "keep_gt"), none_union=ef_eval(VP0, set(), "keep_union"))
            for setting, rk in (("ref", "keep_gt"), ("pred", "keep_pred")):
                VP = {ph: dict(VP0[ph], keep=VP0[ph][rk]) for ph in ("ED", "ES")}
                T = rb.patient(VP, rho)
                if T is None: r[f"skip_{setting}"] = True; continue
                Pd, items = T["Pd"], T["items"]; isES = np.array([ph == "ES" for ph, z in items])
                absz = {ph: np.where(VP[ph]["keep"])[0] for ph in ("ED", "ES")}
                ab = [(ph, int(absz[ph][z])) for ph, z in items]
                bd = basal_dist(Pd); dist = np.array([bd[ph][z] for ph, z in items])
                sc = {"conf_ne": T["sc"]["conf_ne"], "R_logit": rb.risk(T, th["theta"], th["mu"], th["sd"]),
                      "S_max": np.concatenate([S[(m, VP[ph]["case"])][0][VP[ph]["keep"]] for ph in ("ED", "ES")]),
                      "basal_first": -(dist * 2 + (~isES)), "ue": T["sc"]["ue"], "ep": T["sc"]["ep"], "ep_omit": T["sc"]["ep_omit"]}
                for rule, s in sc.items():
                    o = np.argsort(-s, kind="stable")
                    for k in KS:
                        pk = {ab[i] for i in o[:k]}
                        r[f"{setting}_{rule}_k{k}"] = ef_eval(VP0, pk, "keep_gt")
                        r[f"{setting}_{rule}_k{k}_union"] = ef_eval(VP0, pk, "keep_union")
                        r[f"{setting}_{rule}_k{k}_out"] = sum(not VP0[ph]["keep_gt"][z] for ph, z in pk) / max(len(pk), 1)
                for k in KS:
                    e = [ef_eval(VP0, {ab[i] for i in rng.choice(len(ab), min(k, len(ab)), replace=False)}, "keep_gt") for _ in range(NR)]
                    r[f"{setting}_random_k{k}"] = float(np.mean(e))
                r[f"{setting}_nslices"] = len(items)
            rows.append(r)
    print(mode, "done", flush=True)

if os.environ.get("E73_FROM_CSV"): D = pd.read_csv(SA + "e73_rows.csv"); D["patient"] = D.patient.astype(str)
else: D = pd.DataFrame(rows); D.to_csv(SA + "e73_rows.csv", index=False)
D = D[D.get("skip_ref", pd.Series(False, index=D.index)).fillna(False).astype(bool) == False].copy()  # ED volume < 1 mL: excluded as in E59
chk = pd.read_csv(SA + "e59_rows.csv"); chk["patient"] = chk.patient.astype(str); chk = chk[chk["mode"].isin(G)]
M = D.merge(chk[["mode", "model", "patient", "none_EF", "ep_omit_k3_EF", "basal_first_k3_EF", "R_logit_k3_EF", "S_max_k3_EF"]], on=["mode", "model", "patient"])
assert len(M) == len(chk) == len(D), (len(M), len(chk), len(D))
for a, b in (("none", "none_EF"), ("ref_ep_omit_k3", "ep_omit_k3_EF"), ("ref_basal_first_k3", "basal_first_k3_EF"), ("ref_R_logit_k3", "R_logit_k3_EF"), ("ref_S_max_k3", "S_max_k3_EF")):
    assert np.allclose(M[a], M[b]), a  # the reference-range setting reproduces E59
D["cl"] = D.group + ":" + D.patient
out = open(SA + "e73.txt", "w")
def P(*a): print(*a); print(*a, file=out, flush=True)
rng = np.random.default_rng(73)
def cboot(x, a, b, n=2000):
    d = (x[a] - x[b]).groupby(x.cl).agg(["sum", "count"]); s, c = d["sum"].values, d["count"].values
    bs = np.array([(lambda i: s[i].sum() / c[i].sum())(rng.integers(0, len(s), len(s))) for _ in range(n)])
    return s.sum() / c.sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
f = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f},{t[2]:+.2f}]"
GR = sorted(D.group.unique())
P(f"E73: {len(D)} rows (G2-G5); reference-range setting reproduces E59 exactly. slices per row: reference range {D.ref_nslices.mean():.1f}, predicted range {D.pred_nslices.mean():.1f}")
for k in KS:
    P(f"\n== mean RV EF error, k = {k}: predicted range (reference range)\nrule          " + " ".join(f"{g:>13s}" for g in GR) + "   mean")
    for rule in ["random"] + RULES:
        a = D.groupby("group")[f"pred_{rule}_k{k}"].mean(); b = D.groupby("group")[f"ref_{rule}_k{k}"].mean()
        P(f"{rule:12s} " + " ".join(f"{a[g]:6.2f} ({b[g]:4.2f})" for g in GR) + f"  {a.mean():5.2f} ({b.mean():.2f})")
    P("share of picks outside the labelled range (predicted-range setting): " + ", ".join(f"{rule} {D[f'pred_{rule}_k{k}_out'].mean():.1%}" for rule in RULES))
P("\n== (i) ep_omit - baseline, predicted range, k = 3")
ok = 0
for b in ("conf_ne", "R_logit", "S_max", "basal_first"):
    ts = {g: cboot(x, "pred_ep_omit_k3", f"pred_{b}_k3") for g, x in D.groupby("group")}
    if b != "basal_first": ok += sum(t[2] < 0 for t in ts.values())
    P(f"  vs {b:11s}: " + " | ".join(f"{g} {f(t)}" for g, t in ts.items()))
P(f"criterion (i): CI below 0 in {ok}/12 -> " + ("HOLDS" if ok == 12 else "NOT MET"))
P("\n== (ii) ep_omit - basal_first, predicted range, k = 1: " + " | ".join(f"{g} {f(cboot(x, 'pred_ep_omit_k1', 'pred_basal_first_k1'))}" for g, x in D.groupby("group")))
P("\n== change from reference range to predicted range (pred - ref), k = 3: " + "; ".join(f"{rule} " + " ".join(f"{g} {f(cboot(x, f'pred_{rule}_k3', f'ref_{rule}_k3'))}" for g, x in D.groupby("group")) for rule in ("ep_omit", "basal_first", "R_logit")))
P("\n== secondary: evaluation on the union of ranges (reference empty outside its labelled slices), k = 3, predicted range")
P("  none " + " ".join(f"{g} {x.none_union.mean():.2f}" for g, x in D.groupby("group")))
for rule in RULES: P(f"  {rule:12s} " + " ".join(f"{g} {x[f'pred_{rule}_k3_union'].mean():.2f}" for g, x in D.groupby("group")))
