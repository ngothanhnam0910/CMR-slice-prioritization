"""E72 (docs/PREREGISTRATION_LOG.md 'E72', POST HOC): when and why ep_omit beats basal_first; G1-G5 official split.
usage: OMP_NUM_THREADS=1 python scripts/e72.py -> qc/e72_rows.csv, qc/e72.txt"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = [sys.argv[0], "test"]
import review_budget24 as rb
SA = rb.SA
G = {"test": "G1", "mxT": "G1", "m1": "G2", "mxF1": "G2", "m2A": "G3", "mxA": "G3", "m2B": "G3", "mxB": "G3", "e52m1": "G4", "e52m2": "G5"}
rho = {int(k): v for k, v in json.load(open(rb.RHO)).items()}


def basal_dist(Pd):  # as e59.basal_dist with key "pa"
    a = Pd["ED"]["pa"]; Z = len(a); first = a[: Z // 2].sum() >= a[Z - Z // 2:].sum()
    return {ph: (np.arange(len(Pd[ph]["pa"])) if first else np.arange(len(Pd[ph]["pa"]))[::-1]).astype(float) for ph in Pd}


rows = []
for mode, g in G.items():
    rb.MODE = mode; V, pats = rb.load_all(rb.cfg())
    for m in V:
        for pt in pats:
            T = rb.patient(V[m][pt], rho)
            if T is None: continue
            Pd, items = T["Pd"], T["items"]; n = len(items)
            isES = np.array([ph == "ES" for ph, z in items])
            bd = basal_dist(Pd); dist = np.array([bd[ph][z] for ph, z in items])
            V0 = {ph: Pd[ph]["pa"].sum() * Pd[ph]["sz"] / 1000 for ph in Pd}
            w = np.array([(100 * V0["ES"] / V0["ED"] ** 2) if ph == "ED" else 100 / V0["ED"] for ph, z in items])
            err = np.array([abs(Pd[ph]["pa"][z] - Pd[ph]["ga"][z]) * Pd[ph]["sz"] / 1000 for ph, z in items]) * w
            om = np.array([Pd[ph]["ga"][z] > 0 and Pd[ph]["pa"][z] == 0 for ph, z in items])
            sc = {"ep_omit": T["sc"]["ep_omit"], "basal_first": -(dist * 2 + (~isES))}
            r = dict(group=g, mode=mode, model=m, patient=str(pt), none=rb.ef_err(Pd, set()), pred_ef=rb.ef(V0["ED"], V0["ES"]))
            picks = {}
            for name, s in sc.items():
                o = np.argsort(-s, kind="stable")
                for k in (1, 3):
                    picks[(name, k)] = set(o[:k]); r[f"{name}_k{k}"] = rb.ef_err(Pd, {items[i] for i in o[:k]})
                r[f"{name}_basalshare3"] = float(np.mean(dist[o[:3]] <= 1))
            r["overlap3"] = len(picks[("ep_omit", 3)] & picks[("basal_first", 3)])
            i0 = int(np.argmax(err)); r["dom_dist"] = dist[i0]; r["dom_ES"] = bool(isES[i0]); r["dom_omit"] = bool(om[i0])
            r["omit"] = "none" if not om.any() else ("basal" if (dist[om] <= 1).any() else "away")
            r["base_share"] = float(err[dist <= 1].sum() / max(err.sum(), 1e-9))
            r["ep_hits_dom"] = i0 in picks[("ep_omit", 3)]; r["bf_hits_dom"] = i0 in picks[("basal_first", 3)]
            rows.append(r)
    print(mode, "done", flush=True)

D = pd.DataFrame(rows); D.to_csv(SA + "e72_rows.csv", index=False)
chk = pd.read_csv(SA + "e59_rows.csv"); chk["patient"] = chk.patient.astype(str)
M = D.merge(chk[["mode", "model", "patient", "ep_omit_k3_EF", "basal_first_k3_EF", "basal_first_k1_EF"]], on=["mode", "model", "patient"])
assert len(M) == len(D) == len(chk) and np.allclose(M.ep_omit_k3, M.ep_omit_k3_EF) and np.allclose(M.basal_first_k3, M.basal_first_k3_EF) and np.allclose(M.basal_first_k1, M.basal_first_k1_EF)
D["cl"] = D.group + ":" + D.patient; D["d1"] = D.ep_omit_k1 - D.basal_first_k1; D["d3"] = D.ep_omit_k3 - D.basal_first_k3

out = open(SA + "e72.txt", "w")
def P(*a): print(*a); print(*a, file=out, flush=True)
rng = np.random.default_rng(72)
def cb(x, col, n=2000):
    d = x.groupby("cl")[col].agg(["sum", "count"]); s, c = d["sum"].values, d["count"].values
    bs = np.array([(lambda i: s[i].sum() / c[i].sum())(rng.integers(0, len(s), len(s))) for _ in range(n)])
    return s.sum() / c.sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
f = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f},{t[2]:+.2f}]"
def gm(x, col):  # mean over groups of group means (as the paper's 'mean')
    return x.groupby("group")[col].mean().mean()
P(f"E72 (POST HOC): {len(D)} rows; reproduces E59 ep_omit / basal_first exactly")
P(f"overall d1 {f(cb(D, 'd1'))}  d3 {f(cb(D, 'd3'))} (pooled rows); mean over groups d1 {gm(D, 'd1'):+.2f} d3 {gm(D, 'd3'):+.2f}")
P(f"rows d3 < -0.5: {(D.d3 < -0.5).mean():.1%}, |d3| <= 0.5: {(D.d3.abs() <= 0.5).mean():.1%}, d3 > +0.5: {(D.d3 > 0.5).mean():.1%}")
P(f"picks among 2 most basal slices of a phase (k=3): ep_omit {D.ep_omit_basalshare3.mean():.1%}, basal_first {D.basal_first_basalshare3.mean():.1%}; overlap of the 3 picks mean {D.overlap3.mean():.2f} (0: {(D.overlap3 == 0).mean():.1%}, 3: {(D.overlap3 == 3).mean():.1%})")
P(f"dominant error slice: basal (dist<=1) {(D.dom_dist <= 1).mean():.1%}; ES {D.dom_ES.mean():.1%}; an omitted slice {D.dom_omit.mean():.1%}; picked at k=3 by ep_omit {D.ep_hits_dom.mean():.1%}, by basal_first {D.bf_hits_dom.mean():.1%}")
D["F1"] = np.where(D.dom_dist <= 1, "basal", "mid/apical")
D["F3"] = pd.cut(D.pred_ef, [-1e9, 40, 60, 1e9], labels=["EF<40", "EF40-60", "EF>60"]).astype(str)
D["F4"] = pd.cut(D.none, [-1, 2, 5, 1e9], labels=["err<2", "err2-5", "err>5"]).astype(str)
D["F5"] = pd.qcut(D.base_share, 3, labels=["base share low", "mid", "high"]).astype(str)
for fac, name in (("F1", "dominant error location"), ("omit", "omission"), ("F3", "predicted RV EF"), ("F4", "error before review"), ("F5", "share of EF-weighted error on the 2 basal slices")):
    P(f"\n== {fac}: {name}")
    for lev, x in D.groupby(fac):
        P(f"  {lev:16s} n {len(x):5d} ({len(x) / len(D):5.1%})  ep_omit k3 {x.ep_omit_k3.mean():.2f} basal_first k3 {x.basal_first_k3.mean():.2f}  d3 {f(cb(x, 'd3'))}  d1 {f(cb(x, 'd1'))}  hits dom ep {x.ep_hits_dom.mean():.0%} bf {x.bf_hits_dom.mean():.0%}")
P("\n== F1 per group, d3")
for g, x in D.groupby("group"):
    P(f"  {g}: " + " | ".join(f"{lev} n {len(y)} {f(cb(y, 'd3'))}" for lev, y in x.groupby("F1")))
P("\n== F1 x omission, d3")
for (a, b), x in D.groupby(["F1", "omit"]):
    P(f"  {a:10s} omit {b:5s} n {len(x):5d}  d3 {f(cb(x, 'd3'))}")
