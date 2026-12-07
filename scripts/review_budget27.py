"""E50/E51 per-patient export (docs/PREREGISTRATION_LOG.md 'E50', 'E51'): W1(r) sweep, W2, W3 (= ep_omit) RV EF errors, predicted / true RV EF, omitted slices.
usage: OMP_NUM_THREADS=1 PYTHONPATH=. python scripts/review_budget27.py <cellmode> -> @OUT_DIR@/qc/review_budget27_{mode}_perpatient.csv"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import review_budget24 as rb
import review_budget26 as r26

SA = rb.SA; KB = rb.KB; MODE = sys.argv[1]
RS = [1.0, 1.25, 1.5, 1.78, 2.0, 2.5, 3.0, 4.0]

if __name__ == "__main__":
    rho = {int(k): v for k, v in json.load(open(rb.RHO)).items()}
    w1 = json.load(open(r26.W1F)); V, pats = rb.load_all(rb.cfg()); rows = []
    for m in V:
        for pt in pats:
            t = rb.patient(V[m][pt], rho)
            if t is None: continue
            Pd, items = t["Pd"], t["items"]; sc = r26.scores(V[m][pt], t, rho, w1)
            vp = {ph: Pd[ph]["pa"].sum() * Pd[ph]["sz"] / 1000.0 for ph in Pd}; vg = {ph: Pd[ph]["ga"].sum() * Pd[ph]["sz"] / 1000.0 for ph in Pd}
            nom = int(sum(((Pd[ph]["pa"] == 0) & (Pd[ph]["ga"] > 0)).sum() for ph in Pd))
            row = dict(mode=MODE, model=m, patient=pt, pred_ef=rb.ef(vp["ED"], vp["ES"]), true_ef=rb.ef(vg["ED"], vg["ES"]), n_omit=nom, none=rb.ef_err(Pd, set()))
            isES = np.array([ph == "ES" for ph, z in items])
            rules = {f"W1r{r}": sc["W0"] * np.where(isES, r, 1.0) for r in RS}; rules["W2"] = sc["W2"]; rules["W3"] = sc["W3"]
            for name, s in rules.items():
                order = np.argsort(-s, kind="stable")
                for k in KB: row[f"{name}_k{k}"] = rb.ef_err(Pd, {items[i] for i in order[:k]})
            rows.append(row)
    pd.DataFrame(rows).to_csv(f"{SA}review_budget27_{MODE}_perpatient.csv", index=False)
    print(f"E50/E51 export {MODE}: {len(rows)} rows")
