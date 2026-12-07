"""E47 evaluation (docs/PREREGISTRATION_LOG.md 'E47'): Sander-inspired slice scores (from sander_e47.py apply) against ep_omit, conf_ne and the E46 Ruckli-inspired risk, same oracle-correction simulation as review_budget24.py.
usage: OMP_NUM_THREADS=1 PYTHONPATH=. python scripts/review_budget25.py <cellmode> | summary
  -> review_budget25{STAG}_{mode}.txt, _cells.csv, _perpatient.csv; summary -> review_budget25_summary.txt"""
import os, sys, json, pickle
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import review_budget24 as rb

SA = rb.SA; KB = rb.KB; MODE = sys.argv[1]
STAG = os.environ.get("SANDER_TAG", "")
RS = f"_rot{os.environ['SANDER_ROT']}" if os.environ.get("SANDER_ROT", "0") != "0" else ""  # E52 M&Ms-2 variant-B orientation
RULES = ["none", "conf_ne", "ep", "ep_omit", "R_logit", "S_max", "S_sum"]
CMP = [("ep_omit", "S_max"), ("ep_omit", "S_sum"), ("ep", "S_max"), ("S_max", "conf_ne"), ("S_max", "R_logit"), ("S_sum", "S_max")]


def evaluate(P):
    rho = {int(k): v for k, v in json.load(open(rb.RHO)).items()}
    th = json.load(open(rb.LOGIT)); S = pickle.load(open(f"{SA}e47_sander{STAG}_{MODE}{RS}.pkl", "rb"))
    V, pats = rb.load_all(rb.cfg()); rng = np.random.default_rng(47)
    P(f"E47 {MODE}: {len(pats)} subjects")
    cells, pp = [], []
    for m in V:
        res = {t: {r: [] for r in RULES} for t in ("EF", "ESV", "EDV")}
        for pt in pats:
            Tt = rb.patient(V[m][pt], rho)
            if Tt is None: continue
            Pd, items = Tt["Pd"], Tt["items"]; sc = {r: Tt["sc"][r] for r in ("conf_ne", "ep", "ep_omit")}
            sc["R_logit"] = rb.risk(Tt, th["theta"], th["mu"], th["sd"])
            for j, key in ((0, "S_max"), (1, "S_sum")):
                sc[key] = np.concatenate([S[(m, V[m][pt][ph]["case"])][j][V[m][pt][ph]["keep"]] for ph in ("ED", "ES")])
                assert len(sc[key]) == len(items)
            e0 = rb.ef_err(Pd, set()); res["EF"]["none"].append([e0] * len(KB)); row = dict(model=m, patient=pt, none=e0)
            for r in RULES[1:]:
                order = np.argsort(-sc[r], kind="stable"); vals = [rb.ef_err(Pd, {items[i] for i in order[:k]}) for k in KB]; res["EF"][r].append(vals)
                for k, x in zip(KB, vals): row[f"{r}_k{k}"] = x
            pp.append(row)
            for tgt, ph in (("ESV", "ES"), ("EDV", "ED")):
                d = Pd[ph]; idx = np.array([i for i, (p2, z) in enumerate(items) if p2 == ph]); zs = np.array([items[i][1] for i in idx])
                e0v = rb.verr(d["pa"], d["ga"], d["sz"]); res[tgt]["none"].append([e0v] * len(KB))
                for r in RULES[1:]:
                    order = zs[np.argsort(-sc[r][idx], kind="stable")]; out = []
                    for k in KB:
                        arr = d["pa"].copy(); s = order[:k]; arr[s] = d["ga"][s]; out.append(rb.verr(arr, d["ga"], d["sz"]))
                    res[tgt][r].append(out)
        row = dict(cell=f"{MODE}:{m}"); P(f"\n== {m}")
        for tgt in ("EF", "ESV", "EDV"):
            Rr = {r: np.array(v) for r, v in res[tgt].items()}; row["n"] = len(Rr["ep_omit"])
            P(f"  [{tgt}] n={row['n']} mean error at k={KB}")
            for r in RULES:
                P(f"    {r:8s} " + " ".join(f"{x:6.2f}" for x in Rr[r].mean(0)))
                for i, k in enumerate(KB): row[f"{tgt}_{r}_k{k}"] = float(Rr[r][:, i].mean())
            for a_, b_ in CMP:
                s_ = []
                for i, k in enumerate(KB):
                    pt_, lo, hi = rb.boot(Rr[a_][:, i] - Rr[b_][:, i], rng)
                    row[f"{tgt}_{a_}-{b_}_k{k}"] = pt_; row[f"{tgt}_{a_}-{b_}_k{k}_lo"] = lo; row[f"{tgt}_{a_}-{b_}_k{k}_hi"] = hi; s_.append(f"k={k} {pt_:+.2f} [{lo:+.2f},{hi:+.2f}]")
                P(f"    {a_}-{b_}: " + "  ".join(s_))
        cells.append(row)
    pd.DataFrame(cells).to_csv(f"{SA}review_budget25{STAG}_{MODE}{RS}_cells.csv", index=False)
    pd.DataFrame(pp).to_csv(f"{SA}review_budget25{STAG}_{MODE}{RS}_perpatient.csv", index=False)


def summary(P):
    D = pd.concat([pd.read_csv(f"{SA}review_budget25{STAG}_{m}_cells.csv") for m in rb.ALL_MODES], ignore_index=True)
    v = lambda n: "supported" if n >= 19 else ("partly" if n >= 14 else "not supported")
    cnt = lambda col: (int((D[col + "_hi"] < 0).sum()), int((D[col + "_lo"] > 0).sum()))
    P(f"cells: {len(D)}")
    for tgt in ("EF", "ESV", "EDV"):
        P(f"\n== RV {tgt}: mean error over cells\n  rule      " + " ".join(f"k={k:<5d}" for k in KB))
        for r in RULES: P(f"  {r:9s} " + " ".join(f"{D[f'{tgt}_{r}_k{k}'].mean():7.2f}" for k in KB))
        for a_, b_ in CMP:
            P(f"  {a_} - {b_}: " + " | ".join(f"k={k}: {D[f'{tgt}_{a_}-{b_}_k{k}'].mean():+.2f} ({cnt(f'{tgt}_{a_}-{b_}_k{k}')[0]} better/{cnt(f'{tgt}_{a_}-{b_}_k{k}')[1]} worse)" for k in KB))
    b, w = cnt("EF_ep_omit-S_max_k3"); P(f"\n== registered verdict S1 (RV EF, k = 3): ep_omit better than S_max in {b}/{len(D)}, worse in {w} -> {v(b)}")
    P("\n== per cell, RV EF k = 3\n  cell        n  " + " ".join(f"{r:>8s}" for r in RULES))
    for _, r in D.iterrows(): P(f"  {r['cell']:10s} {int(r['n']):4d} " + " ".join(f"{r[f'EF_{x}_k3']:8.2f}" for x in RULES))
    # E44-style readout, descriptive
    PP = pd.concat([pd.read_csv(f"{SA}review_budget25{STAG}_{m}_perpatient.csv").assign(mode=m) for m in rb.ALL_MODES], ignore_index=True)
    PP["cell"] = PP["mode"] + ":" + PP["model"]
    for Tthr in (5, 10):
        sh = {r: PP.groupby("cell").apply(lambda g: (g[r if r == "none" else f"{r}_k3"] > Tthr).mean()).mean() for r in ("none", "conf_ne", "R_logit", "S_max", "ep_omit")}
        P(f"\n== share of patients with |RV EF error| > {Tthr} points after 3 slices (mean over cells): " + "; ".join(f"{r} {x:.3f}" for r, x in sh.items()))


if __name__ == "__main__":
    out = open(f"{SA}review_budget25{STAG}_{MODE}{RS}.txt", "w")
    def P(*a): print(*a, flush=True); print(*a, file=out, flush=True)
    summary(P) if MODE == "summary" else evaluate(P)
