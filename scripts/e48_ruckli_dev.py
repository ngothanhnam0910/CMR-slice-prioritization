"""E48 (docs/PREREGISTRATION_LOG.md 'E48'): select the Ruckli-inspired configuration on the ACDC development pool.
Grid: dilation {1, 3, 5} x {R_unc, R_mult, R_logit}; objective = mean RV EF error at k = 3 (mean over A1, A2), R_logit cross-fitted by patient (5-fold).
usage: OMP_NUM_THREADS=1 PYTHONPATH=. python scripts/e48_ruckli_dev.py -> @OUT_DIR@/qc/e48_ruckli_dev.txt, e48_ruckli_selected.json"""
import os, sys, json
import numpy as np, pandas as pd
sys.argv = [sys.argv[0], "fit"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import review_budget24 as rb
from scipy.optimize import minimize

SA = rb.SA; K = 3
out = open(SA + "e48_ruckli_dev.txt", "w")
def P(*a): print(*a, flush=True); print(*a, file=out, flush=True)


def fitw(X, y, w):
    def loss(th):
        z = th[0] + X @ th[1:]; pr = np.clip(1 / (1 + np.exp(-z)), 1e-7, 1 - 1e-7)
        return -(w * (y * np.log(pr) + (1 - y) * np.log(1 - pr))).sum() / w.sum()
    return minimize(loss, np.zeros(5), method="L-BFGS-B", bounds=[(-10, 10), (-10, 10), (0, None), (0, None), (0, None)]).x


rho = {int(k): v for k, v in json.load(open(rb.RHO)).items()}
res = {}
for dil in (1, 3, 5):
    rb.DIL = dil
    V, pats = rb.load_all(rb.cfg())
    TT = {(m, pt): rb.patient(V[m][pt], rho) for m in V for pt in pats}
    TT = {k: t for k, t in TT.items() if t is not None}
    # training rows for the logistic model (non-empty slices), image weights as in E46
    rows = []
    for (m, pt), t in TT.items():
        for ph in ("ED", "ES"):
            sel = np.array([p2 == ph for p2, z in t["items"]]); nfi = t["nf"][sel].sum()
            for i in np.where(sel & ~t["emp"])[0]:
                rows.append(dict(pt=pt, img_nf=nfi, y=float(t["nf"][i] > 0), U=t["Ur"][i], SEF=t["S"]["EF"][i], SESV=t["S"]["ESV"][i], SEDV=t["S"]["EDV"][i]))
    D = pd.DataFrame(rows); D["w"] = 0.1 + 0.9 * D.img_nf / max(D.img_nf.max(), 1)
    up = sorted(pats); fold = {p: i % 5 for i, p in enumerate(up)}
    th_f = {}
    for f in range(5):
        tr = D[D.pt.map(fold) != f]; X = tr[["U", "SEF", "SESV", "SEDV"]].values; mu, sd = X.mean(0), X.std(0)
        th_f[f] = (fitw((X - mu) / sd, tr.y.values, tr.w.values), mu, sd)
    err = {r: [] for r in ("R_unc", "R_mult", "R_logit", "ep_omit")}
    for (m, pt), t in TT.items():
        th, mu, sd = th_f[fold[pt]]
        sc = {"R_unc": t["sc"]["R_unc"], "R_mult": t["sc"]["R_mult"], "R_logit": rb.risk(t, th, mu, sd), "ep_omit": t["sc"]["ep_omit"]}
        for r, s in sc.items():
            order = np.argsort(-s, kind="stable"); err[r].append((m, rb.ef_err(t["Pd"], {t["items"][i] for i in order[:K]})))
    for r, v in err.items():
        d = pd.DataFrame(v, columns=["m", "e"]); res[(dil, r)] = d.groupby("m").e.mean().mean()
        P(f"dilation {dil} {r:8s}: pool RV EF error at k=3 = {res[(dil, r)]:.3f} (A1 {d[d.m == 'A1'].e.mean():.3f}, A2 {d[d.m == 'A2'].e.mean():.3f})")
grid = {k: v for k, v in res.items() if k[1] != "ep_omit"}
best = min(grid, key=grid.get)
if grid[best] > grid[(3, "R_logit")] - 0.01: best = (3, "R_logit")
P(f"\nselected: dilation {best[0]}, {best[1]} (pool error {grid[best]:.3f}; registered default dilation 3 R_logit {grid[(3, 'R_logit')]:.3f}); ep_omit reference (in-sample constants) {res[(3, 'ep_omit')]:.3f}")
json.dump(dict(dil=int(best[0]), rule=best[1], pool_error=float(grid[best])), open(SA + "e48_ruckli_selected.json", "w"))
