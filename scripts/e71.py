"""E71 (docs/PREREGISTRATION_LOG.md 'E71'): component ablation table and separate rho_1 / rho_2 sensitivity, G1-G5 (official split).
usage: OMP_NUM_THREADS=1 python scripts/e71.py -> qc/e71_rows.csv, qc/e71.txt"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = [sys.argv[0], "test"]
import review_budget24 as rb
SA = rb.SA; KS = [1, 3]
G = {"test": "G1", "mxT": "G1", "m1": "G2", "mxF1": "G2", "m2A": "G3", "mxA": "G3", "m2B": "G3", "mxB": "G3", "e52m1": "G4", "e52m2": "G5"}
rho0 = {int(k): v for k, v in json.load(open(rb.RHO)).items()}
R1, R2 = rho0[1], rho0[2]
RHOV = {"r1x0.5": {1: R1 * .5, 2: R2}, "r1x1.5": {1: R1 * 1.5, 2: R2},
        "r2x0": {1: R1, 2: 0.0}, "r2x0.5": {1: R1, 2: R2 * .5}, "r2x1.5": {1: R1, 2: R2 * 1.5}, "r2x2": {1: R1, 2: R2 * 2}, "r2=r1": {1: R1, 2: R1},
        "bothx0.5": {1: R1 * .5, 2: R2 * .5}, "bothx1.5": {1: R1 * 1.5, 2: R2 * 1.5}}

rows = []
for mode, g in G.items():
    rb.MODE = mode; V, pats = rb.load_all(rb.cfg())
    for m in V:
        for pt in pats:
            VP = V[m][pt]; T = rb.patient(VP, rho0)
            if T is None: continue
            Pd, items = T["Pd"], T["items"]
            isES = np.array([ph == "ES" for ph, z in items])
            sc = {"ue": T["sc"]["ue"], "ueo": T["sc"]["ueo"], "ep": T["sc"]["ep"], "W1": T["sc"]["ueo"] * np.where(isES, 1.78, 1.0), "ep_omit": T["sc"]["ep_omit"]}
            for name, rh in RHOV.items(): sc[name] = rb.patient(VP, rh)["sc"]["ep_omit"]
            r = dict(group=g, mode=mode, model=m, patient=str(pt), none=rb.ef_err(Pd, set()))
            for ph in ("ED", "ES"):
                k_ = VP[ph]["keep"]; cand = VP[ph]["cand"][k_]; nn = VP[ph]["nn"][k_]
                r[f"n1_{ph}"] = int((cand & (nn == 1)).sum()); r[f"n2_{ph}"] = int((cand & (nn == 2)).sum())
            for name, s in sc.items():
                o = np.argsort(-s, kind="stable")
                for k in KS: r[f"{name}_k{k}"] = rb.ef_err(Pd, {items[i] for i in o[:k]})
            rows.append(r)
    print(mode, "done", flush=True)

D = pd.DataFrame(rows); D.to_csv(SA + "e71_rows.csv", index=False); D["cl"] = D.group + ":" + D.patient
chk = pd.read_csv(SA + "e59_rows.csv"); chk["patient"] = chk.patient.astype(str)
M = D.merge(chk[["mode", "model", "patient", "ep_omit_k3_EF", "ue_k3_EF", "ep_k1_EF"]], on=["mode", "model", "patient"])
assert len(M) == len(D) == len(chk), (len(M), len(D), len(chk))
assert np.allclose(M.ep_omit_k3, M.ep_omit_k3_EF) and np.allclose(M.ue_k3, M.ue_k3_EF) and np.allclose(M.ep_k1, M.ep_k1_EF)  # reproduces E59

out = open(SA + "e71.txt", "w")
def P(*a): print(*a); print(*a, file=out, flush=True)
rng = np.random.default_rng(71)
def cboot(x, a, b, n=2000):
    d = (x[a] - x[b]).groupby(x.cl).agg(["sum", "count"]); s, c = d["sum"].values, d["count"].values
    bs = np.array([(lambda i: s[i].sum() / c[i].sum())(rng.integers(0, len(s), len(s))) for _ in range(n)])
    return s.sum() / c.sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
f = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f},{t[2]:+.2f}]"
GR = sorted(D.group.unique())
P(f"E71: {len(D)} rows (reproduces E59 ep_omit / ue / ep exactly); rho_1 {R1}, rho_2 {R2}")
P("candidates on evaluated slices (sum ED+ES), per group: " + " | ".join(f"{g} n1 {int((x.n1_ED + x.n1_ES).sum())} n2 {int((x.n2_ED + x.n2_ES).sum())} (rows with n2>0: {int(((x.n2_ED + x.n2_ES) > 0).sum())})" for g, x in D.groupby("group")))
for k in KS:
    P(f"\n== (a) ablation, mean RV EF error k = {k}\nrule        " + " ".join(f"{g:>6s}" for g in GR) + "   mean")
    for rule in ["none", "ue", "ueo", "ep", "W1", "ep_omit"]:
        col = "none" if rule == "none" else f"{rule}_k{k}"; gm = D.groupby("group")[col].mean()
        P(f"{rule:10s} " + " ".join(f"{v:6.2f}" for v in gm.values) + f" {gm.mean():6.2f}")
    for rule in ["ue", "ueo", "ep", "W1"]:
        P(f"  {rule} - ep_omit: " + " | ".join(f"{g} {f(cboot(x, f'{rule}_k{k}', f'ep_omit_k{k}'))}" for g, x in D.groupby("group")))
P("\n== (b) rho sensitivity, variant - ep_omit, mean RV EF error (k = 3 with CI; k = 1 point estimate)")
verdict = {}
for name in list(RHOV) + ["ep"]:
    ts = {g: cboot(x, f"{name}_k3", "ep_omit_k3") for g, x in D.groupby("group")}
    d1 = D.groupby("group").apply(lambda x: (x[f"{name}_k1"] - x["ep_omit_k1"]).mean())
    P(f"{name:9s} k3: " + " | ".join(f"{g} {f(t)}" for g, t in ts.items()) + f" | mean {np.mean([t[0] for t in ts.values()]):+.2f}   k1 mean {d1.mean():+.2f} (max |.| {d1.abs().max():.2f})")
    key = "rho_1" if name.startswith("r1") else "rho_2" if name.startswith("r2") else None
    if key: verdict.setdefault(key, []).extend((name, g, t[0]) for g, t in ts.items() if abs(t[0]) > 0.10)
for key in ("rho_1", "rho_2"):
    ex = verdict.get(key, [])
    P(f"\n{key}: " + ("ROBUST (every variant within 0.10 in every group)" if not ex else "NOT robust: " + ", ".join(f"{n} {g} {d:+.2f}" for n, g, d in ex)))
