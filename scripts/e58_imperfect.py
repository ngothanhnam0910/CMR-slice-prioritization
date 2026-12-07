"""E58 imperfect correction (docs/PREREGISTRATION_LOG.md 'E57, E58'): reviewed slice area -> pa + alpha (ga - pa) -> qc/e58_rows.csv, qc/e58.txt"""
import os, sys, json, pickle
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = [sys.argv[0], "test"]
import review_budget24 as rb
SA = rb.SA; K = 3; AL = [1.0, 0.75, 0.5]
G = {"test": "G1", "mxT": "G1", "m1": "G2", "mxF1": "G2", "m2A": "G3", "mxA": "G3", "m2B": "G3", "mxB": "G3", "e52m1": "G4", "e52m2": "G5"}
rho = {int(k): v for k, v in json.load(open(rb.RHO)).items()}; th = json.load(open(rb.LOGIT))
def err(Pd, fixed, a):
    v, g = {}, {}
    for ph, d in Pd.items():
        arr = d["pa"].copy()
        for (p2, z) in fixed:
            if p2 == ph: arr[z] = d["pa"][z] + a * (d["ga"][z] - d["pa"][z])
        v[ph] = arr.sum() * d["sz"] / 1000.0; g[ph] = d["ga"].sum() * d["sz"] / 1000.0
    return abs(rb.ef(v["ED"], v["ES"]) - rb.ef(g["ED"], g["ES"]))
rows = []
for mode, grp in G.items():
    rb.MODE = mode; V, pats = rb.load_all(rb.cfg()); S = pickle.load(open(f"{SA}e47_sander_{mode}.pkl", "rb"))
    for m in V:
        for pt in pats:
            T = rb.patient(V[m][pt], rho)
            if T is None: continue
            Pd, items = T["Pd"], T["items"]
            sc = {r: T["sc"][r] for r in ("conf_ne", "ep_omit")}; sc["R_logit"] = rb.risk(T, th["theta"], th["mu"], th["sd"])
            sc["S_max"] = np.concatenate([S[(m, V[m][pt][ph]["case"])][0][V[m][pt][ph]["keep"]] for ph in ("ED", "ES")])
            r = dict(group=grp, mode=mode, model=m, patient=str(pt), none=err(Pd, set(), 1.0))
            for rule, s in sc.items():
                pick = {items[i] for i in np.argsort(-s, kind="stable")[:K]}
                for a in AL: r[f"{rule}_a{a}"] = err(Pd, pick, a)
            rows.append(r)
    print(mode, "done", flush=True)
D = pd.DataFrame(rows); D.to_csv(SA + "e58_rows.csv", index=False); D["cl"] = D.group + ":" + D.patient
out = open(SA + "e58.txt", "w")
def P(*a): print(*a); print(*a, file=out)
rng = np.random.default_rng(58)
def cboot(x, a, b, n=2000):
    d = (x[a] - x[b]).groupby(x.cl).agg(["sum", "count"]); s, c = d["sum"].values, d["count"].values
    bs = [(lambda i: s[i].sum() / c[i].sum())(rng.integers(0, len(s), len(s))) for _ in range(n)]
    return s.sum() / c.sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
f = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f},{t[2]:+.2f}]"
for a in AL:
    P(f"\n== alpha = {a} (share of the slice error the reviewer removes), RV EF k = 3")
    ok = 0
    for g, x in D.groupby("group"):
        ts = [cboot(x, f"ep_omit_a{a}", f"{b}_a{a}") for b in ("conf_ne", "R_logit", "S_max")]
        ok += all(t[2] < 0 for t in ts)
        P(f"{g}: none {x.none.mean():.2f} conf_ne {x[f'conf_ne_a{a}'].mean():.2f} R_logit {x[f'R_logit_a{a}'].mean():.2f} S_max {x[f'S_max_a{a}'].mean():.2f} ep_omit {x[f'ep_omit_a{a}'].mean():.2f} | vs conf {f(ts[0])} vs R {f(ts[1])} vs S {f(ts[2])}")
    P(f"groups where ep_omit beats all three: {ok}/5" + ((" -> ranking robust to imperfect correction" if ok >= 4 else " -> not robust") if a == 0.5 else ""))
