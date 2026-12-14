"""E77 (docs/PREREGISTRATION_LOG.md 'E77'): adaptive stopping -- review along an order, stop when the last correction changed the predicted RV EF by < tau points.
usage: OMP_NUM_THREADS=1 python scripts/e77.py -> qc/e77.txt, qc/e77_rows.csv"""
import os, sys, json, pickle
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = [sys.argv[0], "test"]
import review_budget24 as rb
SA = rb.SA
G = {"test": "G1", "mxT": "G1", "m1": "G2", "mxF1": "G2", "m2A": "G3", "mxA": "G3", "m2B": "G3", "mxB": "G3", "e52m1": "G4", "e52m2": "G5"}
MODES = ["test", "mxT", "m1", "mxF1", "m2A", "mxA", "m2B", "mxB", "e52m1", "e52m2"]
rho = {int(k): v for k, v in json.load(open(rb.RHO)).items()}; th = json.load(open(rb.LOGIT))
KMAX = 8; TAUS = [0.5, 1.0, 2.0]; ORD = ["ep_omit", "basal_first", "R_logit"]


def basal_dist(Pd):
    a = Pd["ED"]["pa"]; Z = len(a); first = a[: Z // 2].sum() >= a[Z - Z // 2:].sum()
    return {ph: (np.arange(len(Pd[ph]["pa"])) if first else np.arange(len(Pd[ph]["pa"]))[::-1]).astype(float) for ph in Pd}


def efs(Pd, fixed):
    v, g = {}, {}
    for ph, d in Pd.items():
        arr = d["pa"].copy()
        for (p2, z) in fixed:
            if p2 == ph: arr[z] = d["ga"][z]
        v[ph] = arr.sum() * d["sz"] / 1000; g[ph] = d["ga"].sum() * d["sz"] / 1000
    return rb.ef(v["ED"], v["ES"]), rb.ef(g["ED"], g["ES"])


rows = []
for mode in MODES:
    rb.MODE = mode; c = rb.cfg(); V, pats = rb.load_all(c)
    for m in V:
        for pt in pats:
            T = rb.patient(V[m][pt], rho)
            if T is None: continue
            Pd, items = T["Pd"], T["items"]; n = len(items)
            isES = np.array([ph == "ES" for ph, z in items]); bd = basal_dist(Pd)
            dist = np.array([bd[ph][z] for ph, z in items])
            sc = {"ep_omit": T["sc"]["ep_omit"], "basal_first": -(dist * 2 + (~isES)), "R_logit": rb.risk(T, th["theta"], th["mu"], th["sd"])}
            ef0, efg = efs(Pd, set())
            r = dict(group=G[mode], mode=mode, model=m, patient=str(pt), none=abs(ef0 - efg))
            for o in ORD:
                order = np.argsort(-sc[o], kind="stable")[:KMAX]
                seq = [ef0]
                for j in range(1, len(order) + 1): seq.append(efs(Pd, {items[i] for i in order[:j]})[0])
                for k in range(1, KMAX + 1): r[f"{o}_k{k}"] = abs(seq[min(k, len(order))] - efg)
                for tau in TAUS:
                    j = 1
                    while j < len(order) and abs(seq[j] - seq[j - 1]) >= tau: j += 1
                    r[f"{o}_S{tau}"] = abs(seq[j] - efg); r[f"{o}_S{tau}_n"] = j
            rows.append(r)
    print(mode, "done", flush=True)

D = pd.DataFrame(rows); D.to_csv(SA + "e77_rows.csv", index=False)
E = pd.read_csv(SA + "e59_rows.csv"); E["patient"] = E.patient.astype(str)
X = D.merge(E[["mode", "model", "patient", "ep_omit_k3_EF", "basal_first_k3_EF", "R_logit_k3_EF"]], on=["mode", "model", "patient"])
assert len(X) == len(D) == len(E), (len(X), len(D), len(E))
for o in ORD: assert np.allclose(X[f"{o}_k3"], X[f"{o}_k3_EF"]), o
D["cl"] = D.group + ":" + D.patient
out = open(SA + "e77.txt", "w")
def P(*a): print(*a); print(*a, file=out, flush=True)
rng = np.random.default_rng(77)


def cboot(x, a, b, n=2000):
    d = (x[a] - x[b]).groupby(x.cl).agg(["sum", "count"]); s, cnt = d["sum"].values, d["count"].values
    bs = np.array([(lambda i: s[i].sum() / cnt[i].sum())(rng.integers(0, len(s), len(s))) for _ in range(n)])
    return s.sum() / cnt.sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


P(f"E77: {len(D)} rows; fixed-k columns reproduce E59 at k = 3 (asserted)")
for o in ORD:
    P(f"\n== order {o}: fixed k (mean over groups)")
    P("  k     " + " ".join(f"{k:5d}" for k in range(1, KMAX + 1)))
    P("  error " + " ".join(f"{D.groupby('group')[f'{o}_k{k}'].mean().mean():5.2f}" for k in range(1, KMAX + 1)))
    for tau in TAUS:
        gm = D.groupby("group")[[f"{o}_S{tau}", f"{o}_S{tau}_n"]].mean()
        nbar = gm[f"{o}_S{tau}_n"].mean(); kf = int(round(nbar))
        harm = (D[f"{o}_S{tau}"] > D.none + 1).groupby(D.group).mean().mean() * 100
        harmk = (D[f"{o}_k{kf}"] > D.none + 1).groupby(D.group).mean().mean() * 100
        cmp_ = []
        for g, x in D.groupby("group"):
            t = cboot(x, f"{o}_S{tau}", f"{o}_k{kf}"); cmp_.append((g, t))
        better = sum(t[2] < 0 for _, t in cmp_)
        P(f"  S({tau}): mean error {gm[f'{o}_S{tau}'].mean():.2f}, mean slices {nbar:.2f} (per group " + ", ".join(f"{v:.1f}" for v in gm[f'{o}_S{tau}_n']) + f"); fixed k = {kf}: {D.groupby('group')[f'{o}_k{kf}'].mean().mean():.2f}; harm > 1 pt {harm:.1f}% (fixed k {harmk:.1f}%)")
        P("     S - fixed k: " + " | ".join(f"{g} {t[0]:+.2f} [{t[1]:+.2f},{t[2]:+.2f}]" for g, t in cmp_) + f"  -> better in {better}/5")
