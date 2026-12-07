"""E57 patient-specific derivative vs fixed phase ratio over the 26 cells (docs/PREREGISTRATION_LOG.md 'E57') -> qc/e57.txt"""
import numpy as np, pandas as pd
SA = "@OUT_DIR@/qc/"
G = {"test": "G1", "mxT": "G1", "m1": "G2", "mxF1": "G2", "m2A": "G3", "mxA": "G3", "m2B": "G3", "mxB": "G3", "e52m1": "G4", "e52m2": "G5"}
RS = [1.0, 1.25, 1.5, 1.78, 2.0, 2.5, 3.0, 4.0]
D = pd.concat([pd.read_csv(f"{SA}review_budget27_{m}_perpatient.csv").assign(mode=m, group=g) for m, g in G.items()], ignore_index=True)
D["patient"] = D.patient.astype(str); D["cl"] = D.group + ":" + D.patient
out = open(SA + "e57.txt", "w")
def P(*a): print(*a); print(*a, file=out)
rng = np.random.default_rng(57)
def cboot(x, a, b, n=2000):
    d = (x[a] - x[b]).groupby(x.cl).agg(["sum", "count"]); s, c = d["sum"].values, d["count"].values
    bs = [(lambda i: s[i].sum() / c[i].sum())(rng.integers(0, len(s), len(s))) for _ in range(n)]
    return s.sum() / c.sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
f = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f},{t[2]:+.2f}]"
worse3, better = 0, {1: 0, 3: 0, 5: 0}
for g, x in D.groupby("group"):
    P(f"\n{g} ({len(x)} rows)")
    for k in (1, 3, 5):
        sw = [x[f"W1r{r}_k{k}"].mean() for r in RS]; rs = RS[int(np.argmin(sw))]
        t = cboot(x, f"W3_k{k}", f"W1r1.78_k{k}"); t2 = cboot(x, f"W3_k{k}", f"W1r{rs}_k{k}")
        P(f"  k={k}: W3 {x[f'W3_k{k}'].mean():.2f} | W1(1.78) {x[f'W1r1.78_k{k}'].mean():.2f} | best r*={rs} {min(sw):.2f} | worst r {max(sw):.2f} || W3-W1(1.78) {f(t)}  W3-W1(r*) {f(t2)}")
        if k == 3 and t[1] > 0: worse3 += 1
        if t[2] < 0: better[k] += 1
P(f"\nE57: groups where W3 is worse than W1(1.78) at k = 3: {worse3}/5 -> " + ("safe without a constant" if worse3 == 0 else "NOT safe everywhere"))
P("groups where W3 better than W1(1.78): " + ", ".join(f"k={k} {n}/5" for k, n in better.items()) + " -> " + ("patient-specific adds" if max(better.values()) >= 3 else "equivalent"))
P("\nby predicted RV EF stratum, all groups pooled, W3 - W1(1.78):")
D["st"] = pd.cut(D.pred_ef, [-1e9, 40, 60, 1e9], labels=["<40", "40-60", ">60"])
for s, x in D.groupby("st", observed=True):
    P(f"  {s:6} n={len(x):5}  " + "  ".join(f"k={k} {f(cboot(x, f'W3_k{k}', f'W1r1.78_k{k}'))}" for k in (1, 3, 5)))
