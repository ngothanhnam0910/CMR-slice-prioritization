"""E68a (docs/PREREGISTRATION_LOG.md 'E68'): random order, harm per draw (k = 3), G1-G5.
usage: OMP_NUM_THREADS=1 python scripts/e68a.py -> qc/e68a.txt, qc/e68a_draws.csv"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = [sys.argv[0], "test"]
import review_budget24 as rb
SA = rb.SA; K = 3; NR = 20
G = {"test": "G1", "mxT": "G1", "m1": "G2", "mxF1": "G2", "m2A": "G3", "mxA": "G3", "m2B": "G3", "mxB": "G3", "e52m1": "G4", "e52m2": "G5"}
rho = {int(k): v for k, v in json.load(open(rb.RHO)).items()}
def apply(Pd, fixed):
    out = {}
    for ph, d in Pd.items():
        arr = d["pa"].copy()
        for (p2, z) in fixed:
            if p2 == ph: arr[z] = d["ga"][z]
        out[ph] = arr
    return out


def metrics(Pd, fixed):
    A = apply(Pd, fixed); v = {ph: A[ph].sum() * Pd[ph]["sz"] / 1000 for ph in Pd}; g = {ph: Pd[ph]["ga"].sum() * Pd[ph]["sz"] / 1000 for ph in Pd}
    return dict(EF=abs(rb.ef(v["ED"], v["ES"]) - rb.ef(g["ED"], g["ES"])), EDV=abs(v["ED"] - g["ED"]) / max(g["ED"], 1e-6) * 100,
                ESV=abs(v["ES"] - g["ES"]) / max(g["ES"], 1e-6) * 100, AREA=sum(np.abs(A[ph] - Pd[ph]["ga"]).sum() * Pd[ph]["sz"] / 1000 for ph in Pd))



rows = []
for mode in G:
    rb.MODE = mode; c = rb.cfg(); V, pats = rb.load_all(c); rng = np.random.default_rng(68)
    for m in V:
        for pt in pats:
            T = rb.patient(V[m][pt], rho)
            if T is None: continue
            Pd, items = T["Pd"], T["items"]; n = len(items)
            none = metrics(Pd, set())["EF"]
            for d in range(NR):
                e = metrics(Pd, {items[i] for i in rng.choice(n, min(K, n), replace=False)})["EF"]
                rows.append(dict(group=G[mode], mode=mode, model=m, patient=str(pt), draw=d, none=none, rand=e))
    print(mode, "done", flush=True)
D = pd.DataFrame(rows); D.to_csv(f"{SA}e68a_draws.csv", index=False)
out = open(f"{SA}e68a.txt", "w")
def P(*a): print(*a); print(*a, file=out, flush=True)
D["inc"] = D.rand > D.none + 1; D["push"] = (D.none <= 5) & (D.rand > 5)
P(f"E68a: {D.groupby(['mode','model','patient']).ngroups} rows x {NR} draws")
P("per draw, pooled over all evaluations (as Table 5): increase > 1: {:.1f}% | if error < 2: {:.1f}% | if error > 5: {:.1f}% | pushed <=5 -> >5: {:.1f}%".format(
    D.inc.mean() * 100, D[D.none < 2].inc.mean() * 100, D[D.none > 5].inc.mean() * 100, D.push.mean() * 100))
M = D.groupby(["group", "mode", "model", "patient"]).agg(none=("none", "first"), rand=("rand", "mean")).reset_index()
P("mean of draws first (E59 convention): increase > 1: {:.1f}% | pushed: {:.1f}%".format((M.rand > M.none + 1).mean() * 100, ((M.none <= 5) & (M.rand > 5)).mean() * 100))
P("mean RV EF error per group (random, k=3): " + " | ".join(f"{g} {x.rand.mean():.2f}" for g, x in D.groupby("group")) + f" | mean of groups {D.groupby('group').rand.mean().mean():.2f}")
