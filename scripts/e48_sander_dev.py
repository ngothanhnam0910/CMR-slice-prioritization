"""E48 (docs/PREREGISTRATION_LOG.md 'E48'): select the Sander-inspired configuration on the ACDC development pool from held-out (4-fold) detector scores.
Grid: w_pos over all patches (_e48all) or scoring-box patches (_e48box), both trained with augmentation x slice score {S_max, S_sum}; objective = mean RV EF error at k = 3 (mean over A1, A2).
usage: OMP_NUM_THREADS=1 PYTHONPATH=. python scripts/e48_sander_dev.py -> @OUT_DIR@/qc/e48_sander_dev.txt, e48_sander_selected.json"""
import os, sys, json, pickle
import numpy as np, pandas as pd
sys.argv = [sys.argv[0], "fit"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import review_budget24 as rb
SA = rb.SA; K = 3
out = open(SA + "e48_sander_dev.txt", "w")
def P(*a): print(*a, flush=True); print(*a, file=out, flush=True)
rho = {int(k): v for k, v in json.load(open(rb.RHO)).items()}
V, pats = rb.load_all(rb.cfg())
res = {}
for tag in ("_e48all", "_e48box"):
    oof = pickle.load(open(f"{SA}e47_sander{tag}_oof.pkl", "rb"))
    for j, sname in ((0, "S_max"), (1, "S_sum")):
        e = {"A1": [], "A2": []}
        for m in V:
            for pt in pats:
                t = rb.patient(V[m][pt], rho)
                if t is None: continue
                s = np.concatenate([oof[(m, V[m][pt][ph]["case"])][j][V[m][pt][ph]["keep"]] for ph in ("ED", "ES")])
                order = np.argsort(-s, kind="stable"); e[m].append(rb.ef_err(t["Pd"], {t["items"][i] for i in order[:K]}))
        res[(tag, sname)] = np.mean([np.mean(e["A1"]), np.mean(e["A2"])])
        P(f"{tag} {sname}: pool RV EF error at k=3 = {res[(tag, sname)]:.3f} (A1 {np.mean(e['A1']):.3f}, A2 {np.mean(e['A2']):.3f})")
best = min(res, key=res.get)
P(f"selected: {best[0]} {best[1]} (pool error {res[best]:.3f})")
json.dump(dict(tag=best[0], rule=best[1], pool_error=float(res[best])), open(SA + "e48_sander_selected.json", "w"))
