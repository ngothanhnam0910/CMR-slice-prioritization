"""FIGURE DATA ONLY (paper budget curves; same rules as E59, budgets 1-8, no new rule). Derived from E59 (RV, simple baselines / secondary endpoints / oracle gap / Holm) and E60 (RB24_CLS=3: LV generality). docs/PREREGISTRATION_LOG.md 'E59-E61'.
usage: OMP_NUM_THREADS=1 python scripts/e59.py            -> qc/e59_rows.csv, qc/e59.txt
       RB24_CLS=3 OMP_NUM_THREADS=1 python scripts/e59.py -> qc/e60_rows.csv, qc/e60.txt
       E59_MODES=e61m1,e61m2 E59_OUT=e61 ...              -> E61 cells (G6 / G7)"""
import os, sys, json, pickle
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = [sys.argv[0], "test"]
import review_budget24 as rb
SA = rb.SA; K = 3; KS = [1, 2, 3, 4, 5, 6, 8]
CLS = int(os.environ.get("RB24_CLS", "1")); LV = CLS == 3
OUT = "fig_budget"
G = {"test": "G1", "mxT": "G1", "m1": "G2", "mxF1": "G2", "m2A": "G3", "mxA": "G3", "m2B": "G3", "mxB": "G3", "e52m1": "G4", "e52m2": "G5", "e61m1": "G6", "e61m2": "G7"}
MODES = os.environ.get("E59_MODES", "test,mxT,m1,mxF1,m2A,mxA,m2B,mxB,e52m1,e52m2").split(",")
rho = {int(k): v for k, v in json.load(open(rb.RHO)).items()}; th = json.load(open(rb.LOGIT))
NR = 0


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


def basal_dist(Pd, key):
    """distance (in kept slices) from the basal end; basal end = half of the kept ED range with more <key> RV/LV volume"""
    a = Pd["ED"][key]; Z = len(a); first = a[: Z // 2].sum() >= a[Z - Z // 2:].sum()
    return {ph: (np.arange(len(Pd[ph]["pa"])) if first else np.arange(len(Pd[ph]["pa"]))[::-1]).astype(float) for ph in Pd}, first


rows = []
for mode in MODES:
    rb.MODE = mode
    c = rb.cfg()
    V, pats = rb.load_all(c)
    S = None
    if not LV:
        try: S = pickle.load(open(f"{SA}e47_sander_{mode}.pkl", "rb"))
        except FileNotFoundError: print("no Sander pkl for", mode)
    rng = np.random.default_rng(59)
    for m in V:
        for pt in pats:
            T = rb.patient(V[m][pt], rho)
            if T is None: continue
            Pd, items = T["Pd"], T["items"]; n = len(items)
            col = lambda key: np.array([Pd[ph][key][z] for ph, z in items])
            sz = np.array([Pd[ph]["sz"] for ph, z in items]) / 1000
            V0 = {ph: Pd[ph]["pa"].sum() * Pd[ph]["sz"] / 1000 for ph in Pd}
            wph = np.array([(100 * V0["ES"] / V0["ED"] ** 2) if ph == "ED" else 100 / V0["ED"] for ph, z in items])
            o = col("ueo") - col("ue")  # > 0 only where the omission term exceeds ue
            om = np.where(o > 0, col("ueo"), 0.0)
            pa = col("pa"); isES = np.array([ph == "ES" for ph, z in items])
            bd, first = basal_dist(Pd, "pa"); _, first_gt = basal_dist(Pd, "ga")
            dist = np.array([bd[ph][z] for ph, z in items])
            sc = {"conf_ne": T["sc"]["conf_ne"], "ue": T["sc"]["ue"], "ep": T["sc"]["ep"],
                  "area": pa * sz, "ep_area": wph * pa * sz,
                  "basal_first": -(dist * 2 + (~isES)), "ES_basal": -(dist + (~isES) * 1000),
                  "sum_entropy": np.nan_to_num(T["Ur"]) * col("ra")}
            if not LV:
                sc["ep_omit"] = T["sc"]["ep_omit"]; sc["ep_area_omit"] = wph * np.maximum(pa, om) * sz
                sc["R_logit"] = rb.risk(T, th["theta"], th["mu"], th["sd"])
                if S is not None: sc["S_max"] = np.concatenate([S[(m, V[m][pt][ph]["case"])][0][V[m][pt][ph]["keep"]] for ph in ("ED", "ES")])
            r = dict(group=G[mode], mode=mode, model=m, patient=str(pt), basal_agree=first == first_gt)
            for k_, v_ in metrics(Pd, set()).items(): r[f"none_{k_}"] = v_
            for rule, s in sc.items():
                order = np.argsort(-s, kind="stable")
                for k in KS:
                    for k_, v_ in metrics(Pd, {items[i] for i in order[:k]}).items(): r[f"{rule}_k{k}_{k_}"] = v_
            for k in KS:
                acc = {}
                for _ in range(NR):
                    for k_, v_ in metrics(Pd, {items[i] for i in rng.choice(n, min(k, n), replace=False)}).items(): acc[k_] = acc.get(k_, 0) + v_ / NR
                for k_, v_ in acc.items(): r[f"random_k{k}_{k_}"] = v_
                fixed = set()
                for _ in range(min(k, n)):
                    best = min((i for i in range(n) if items[i] not in fixed), key=lambda i: rb.ef_err(Pd, fixed | {items[i]}))
                    fixed.add(items[best])
                for k_, v_ in metrics(Pd, fixed).items(): r[f"oracle_k{k}_{k_}"] = v_
            rows.append(r)
    print(mode, "done", flush=True)

D = pd.DataFrame(rows); D.to_csv(f"{SA}{OUT}_rows.csv", index=False); print("saved", len(D))
