"""E49 (docs/PREREGISTRATION_LOG.md 'E49'): how the effect of a slice on EF is computed, with uncertainty mass and omission term fixed (ueo).
W0 = ueo; W1 = ueo x constant phase weights from the ACDC pool; W2 = ueo x Ruckli perturbation sensitivity of RV EF; W3 = ep_omit (closed-form patient-specific derivative).
usage: OMP_NUM_THREADS=1 PYTHONPATH=. python scripts/review_budget26.py w1 | <cellmode> | summary"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import review_budget24 as rb

SA = rb.SA; KB = rb.KB; MODE = sys.argv[1]; W1F = SA + "e49_w1_const.json"
RULES = ["none", "W0", "W1", "W2", "W3"]
CMP = [("W3", "W2"), ("W3", "W1"), ("W1", "W0"), ("W2", "W0"), ("W3", "W0")]


def scores(VP, t, rho, w1):
    Pd, items = t["Pd"], t["items"]; sz = np.array([Pd[ph]["sz"] for ph, z in items]) / 1000.0
    ueo = np.array([Pd[ph]["ueo"][z] for ph, z in items]) * sz
    o = np.concatenate([np.where(VP[ph]["cand"], np.array([rho.get(int(n), 0.0) for n in VP[ph]["nn"]]) * VP[ph]["nb"], 0.0)[VP[ph]["keep"]] for ph in ("ED", "ES")])
    V0 = {ph: Pd[ph]["pa"].sum() * Pd[ph]["sz"] / 1000.0 for ph in Pd}; ef0 = rb.ef(V0["ED"], V0["ES"])
    S2 = t["S"]["EF"].copy()
    for i, (ph, z) in enumerate(items):
        if t["emp"][i] and o[i] > 0:   # empty prediction: include the omission estimate of the slice
            Vm = dict(V0); Vm[ph] = V0[ph] + o[i] * sz[i]; S2[i] = abs(rb.ef(Vm["ED"], Vm["ES"]) - ef0) / max(abs(ef0), 1.0)
    isES = np.array([ph == "ES" for ph, z in items])
    return {"W0": ueo, "W1": ueo * np.where(isES, w1["ES"], w1["ED"]), "W2": ueo * S2, "W3": t["sc"]["ep_omit"]}


def main():
    out = open(f"{SA}review_budget26_{MODE}.txt", "w")
    def P(*a): print(*a, flush=True); print(*a, file=out, flush=True)
    rho = {int(k): v for k, v in json.load(open(rb.RHO)).items()}
    if MODE == "summary":
        D = pd.concat([pd.read_csv(f"{SA}review_budget26_{m}_cells.csv") for m in rb.ALL_MODES], ignore_index=True)
        v = lambda n: "supported" if n >= 19 else ("partly" if n >= 14 else "not supported")
        cnt = lambda c: (int((D[c + "_hi"] < 0).sum()), int((D[c + "_lo"] > 0).sum()))
        P(f"cells: {len(D)}\n== RV EF mean error over cells\n  rule  " + " ".join(f"k={k:<5d}" for k in KB))
        for r in RULES: P(f"  {r:5s} " + " ".join(f"{D[f'EF_{r}_k{k}'].mean():7.2f}" for k in KB))
        for a_, b_ in CMP: P(f"  {a_} - {b_}: " + " | ".join(f"k={k}: {D[f'EF_{a_}-{b_}_k{k}'].mean():+.2f} ({cnt(f'EF_{a_}-{b_}_k{k}')[0]}/{cnt(f'EF_{a_}-{b_}_k{k}')[1]})" for k in KB))
        for name, c in (("C1 W3 - W2 (ours vs perturbation)", "EF_W3-W2_k3"), ("C2 W3 - W1 (patient-specific vs constant phase weights)", "EF_W3-W1_k3")):
            b, w = cnt(c); P(f"  {name}: better {b}/{len(D)}, worse {w} -> {v(b)}")
        P("\n== per cell, RV EF k = 3\n  cell        " + " ".join(f"{r:>6s}" for r in RULES))
        for _, r in D.iterrows(): P(f"  {r['cell']:10s} " + " ".join(f"{r[f'EF_{x}_k3']:6.2f}" for x in RULES))
        return
    sys.argv = [sys.argv[0], "fit" if MODE == "w1" else MODE]; rb.MODE = sys.argv[1]
    V, pats = rb.load_all(rb.cfg())
    if MODE == "w1":
        ved, ves = [], []
        for m in V:
            for pt in pats:
                t = rb.patient(V[m][pt], rho)
                if t is None: continue
                Pd = t["Pd"]; ved.append(Pd["ED"]["pa"].sum() * Pd["ED"]["sz"] / 1000.0); ves.append(Pd["ES"]["pa"].sum() * Pd["ES"]["sz"] / 1000.0)
        mved, mves = float(np.mean(ved)), float(np.mean(ves))
        w1 = {"ED": 100 * mves / mved ** 2, "ES": 100 / mved, "mean_VED": mved, "mean_VES": mves, "n": len(ved)}
        json.dump(w1, open(W1F, "w")); P(f"E49 W1 constants from the ACDC pool (predicted RV, A1 + A2): {w1}"); return
    w1 = json.load(open(W1F)); rng = np.random.default_rng(49); cells = []
    P(f"E49 {MODE}: {len(pats)} subjects; W1 constants {w1}")
    for m in V:
        res = {r: [] for r in RULES}
        for pt in pats:
            t = rb.patient(V[m][pt], rho)
            if t is None: continue
            sc = scores(V[m][pt], t, rho, w1); e0 = rb.ef_err(t["Pd"], set()); res["none"].append([e0] * len(KB))
            for r, s in sc.items():
                order = np.argsort(-s, kind="stable"); res[r].append([rb.ef_err(t["Pd"], {t["items"][i] for i in order[:k]}) for k in KB])
        row = dict(cell=f"{MODE}:{m}"); Rr = {r: np.array(x) for r, x in res.items()}; row["n"] = len(Rr["W3"])
        P(f"\n== {m} n={row['n']}")
        for r in RULES:
            P(f"    {r:4s} " + " ".join(f"{x:6.2f}" for x in Rr[r].mean(0)))
            for i, k in enumerate(KB): row[f"EF_{r}_k{k}"] = float(Rr[r][:, i].mean())
        for a_, b_ in CMP:
            s_ = []
            for i, k in enumerate(KB):
                pt_, lo, hi = rb.boot(Rr[a_][:, i] - Rr[b_][:, i], rng); row[f"EF_{a_}-{b_}_k{k}"] = pt_; row[f"EF_{a_}-{b_}_k{k}_lo"] = lo; row[f"EF_{a_}-{b_}_k{k}_hi"] = hi
                s_.append(f"k={k} {pt_:+.2f} [{lo:+.2f},{hi:+.2f}]")
            P(f"    {a_}-{b_}: " + "  ".join(s_))
        cells.append(row)
    pd.DataFrame(cells).to_csv(f"{SA}review_budget26_{MODE}_cells.csv", index=False)


if __name__ == "__main__":
    main()
