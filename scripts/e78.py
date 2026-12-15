"""E78 (docs/PREREGISTRATION_LOG.md 'E78'): fixed ES:ED ratio sweep vs the patient-specific EF derivative, G1-G5 (official split).
usage: OMP_NUM_THREADS=1 python scripts/e78.py -> qc/e78_rows.csv, qc/e78.txt"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = [sys.argv[0], "test"]
import review_budget24 as rb
SA = rb.SA; KS = [1, 3]; RS = [1.0, 1.25, 1.5, 1.78, 2.0, 2.5, 3.0, 4.0]
G = {"test": "G1", "mxT": "G1", "m1": "G2", "mxF1": "G2", "m2A": "G3", "mxA": "G3", "m2B": "G3", "mxB": "G3", "e52m1": "G4", "e52m2": "G5"}
rho0 = {int(k): v for k, v in json.load(open(rb.RHO)).items()}

rows = []
for mode, g in G.items():
    rb.MODE = mode; V, pats = rb.load_all(rb.cfg())
    for m in V:
        for pt in pats:
            T = rb.patient(V[m][pt], rho0)
            if T is None: continue
            Pd, items = T["Pd"], T["items"]; isES = T["isES"]
            V0 = {ph: Pd[ph]["pa"].sum() * Pd[ph]["sz"] / 1000.0 for ph in Pd}
            sc = {"ep_omit": T["sc"]["ep_omit"]}
            for r_ in RS: sc[f"W{r_}"] = T["sc"]["ueo"] * np.where(isES, r_, 1.0)
            r = dict(group=g, mode=mode, model=m, patient=str(pt), pEF=rb.ef(V0["ED"], V0["ES"]), none=rb.ef_err(Pd, set()))
            for name, s in sc.items():
                o = np.argsort(-s, kind="stable")
                for k in KS: r[f"{name}_k{k}"] = rb.ef_err(Pd, {items[i] for i in o[:k]})
            rows.append(r)
    print(mode, "done", flush=True)

D = pd.DataFrame(rows); D.to_csv(SA + "e78_rows.csv", index=False); D["cl"] = D.group + ":" + D.patient
chk = pd.read_csv(SA + "e71_rows.csv"); chk["patient"] = chk.patient.astype(str)
M = D.merge(chk[["mode", "model", "patient", "ep_omit_k3", "W1_k3", "W1_k1"]], on=["mode", "model", "patient"], suffixes=("", "_c"))
assert len(M) == len(D) == len(chk) and np.allclose(M.ep_omit_k3, M.ep_omit_k3_c) and np.allclose(M["W1.78_k3"], M.W1_k3) and np.allclose(M["W1.78_k1"], M.W1_k1)

out = open(SA + "e78.txt", "w")
def P(*a): print(*a); print(*a, file=out, flush=True)
rng = np.random.default_rng(78)
def cboot(x, a, b, n=2000):
    d = (x[a] - x[b]).groupby(x.cl).agg(["sum", "count"]); s, c = d["sum"].values, d["count"].values
    bs = np.array([(lambda i: s[i].sum() / c[i].sum())(rng.integers(0, len(s), len(s))) for _ in range(n)])
    return s.sum() / c.sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
f = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f},{t[2]:+.2f}]"
GR = sorted(D.group.unique())
P(f"E78: {len(D)} rows (reproduces E71 ep_omit and W1 = W(1.78))")
best = {}
for k in KS:
    P(f"\n== mean RV EF error k = {k}\nrule        " + " ".join(f"{g:>6s}" for g in GR) + "   mean")
    means = {}
    for name in ["none"] + [f"W{r_}" for r_ in RS] + ["ep_omit"]:
        col = "none" if name == "none" else f"{name}_k{k}"; gm = D.groupby("group")[col].mean(); means[name] = gm.mean()
        P(f"{name:10s} " + " ".join(f"{v:6.2f}" for v in gm.values) + f" {gm.mean():6.2f}")
    b = min((n for n in means if n.startswith("W")), key=lambda n: means[n]); best[k] = b
    P(f"best constant at k = {k}: {b} ({means[b]:.2f}); ep_omit {means['ep_omit']:.2f}; criterion ep_omit <= best + 0.05: {means['ep_omit'] <= means[b] + 0.05}")
    for ref in ["W1.78", b]:
        P(f"  ep_omit - {ref}: " + " | ".join(f"{g} {f(cboot(x, f'ep_omit_k{k}', f'{ref}_k{k}'))}" for g, x in D.groupby("group")))
P("\n== by predicted RV EF, ep_omit - W(1.78), pooled rows")
D["ef_bin"] = pd.cut(D.pEF, [-1e9, 40, 60, 1e9], labels=["<40", "40-60", ">60"])
for b_, x in D.groupby("ef_bin", observed=True):
    P(f"  {b_:6s} n {len(x):5d}: k1 {f(cboot(x, 'ep_omit_k1', 'W1.78_k1'))} | k3 {f(cboot(x, 'ep_omit_k3', 'W1.78_k3'))}")
