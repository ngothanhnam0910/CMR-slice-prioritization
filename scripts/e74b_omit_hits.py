"""E74b (descriptive, for the wording of the omission argument): share of patient-model rows with an omitted RV slice in which each order's 3 picks include an omitted slice; G1-G5.
usage: OMP_NUM_THREADS=1 python scripts/e74b_omit_hits.py -> qc/e74b.txt"""
import os, sys, json, pickle
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = [sys.argv[0], "test"]
import review_budget24 as rb
SA = rb.SA
G = {"test": "G1", "mxT": "G1", "m1": "G2", "mxF1": "G2", "m2A": "G3", "mxA": "G3", "m2B": "G3", "mxB": "G3", "e52m1": "G4", "e52m2": "G5"}
rho = {int(k): v for k, v in json.load(open(rb.RHO)).items()}; th = json.load(open(rb.LOGIT))
rows = []
for mode, g in G.items():
    rb.MODE = mode; V, pats = rb.load_all(rb.cfg()); S = pickle.load(open(f"{SA}e47_sander_{mode}.pkl", "rb"))
    for m in V:
        for pt in pats:
            T = rb.patient(V[m][pt], rho)
            if T is None: continue
            Pd, items = T["Pd"], T["items"]
            om = {(ph, z) for ph, z in items if Pd[ph]["ga"][z] > 0 and Pd[ph]["pa"][z] == 0}
            if not om: continue
            sc = {"conf_ne": T["sc"]["conf_ne"], "R_logit": rb.risk(T, th["theta"], th["mu"], th["sd"]),
                  "S_max": np.concatenate([S[(m, V[m][pt][ph]["case"])][0][V[m][pt][ph]["keep"]] for ph in ("ED", "ES")]), "ue": T["sc"]["ue"], "ep_omit": T["sc"]["ep_omit"]}
            r = dict(group=g)
            for k, s in sc.items(): r[k] = any(items[i] in om for i in np.argsort(-s, kind="stable")[:3])
            rows.append(r)
    print(mode, "done", flush=True)
D = pd.DataFrame(rows)
with open(SA + "e74b.txt", "w") as f:
    t = "E74b rows with an omitted RV slice whose 3 picks include one (share)\n" + D.groupby("group").mean().round(3).to_string() + f"\nall {len(D)} rows: " + ", ".join(f"{k} {D[k].mean():.1%}" for k in ("conf_ne", "R_logit", "S_max", "ue", "ep_omit"))
    print(t); f.write(t + "\n")
