"""E52 registered verdicts (docs/PREREGISTRATION_LOG.md 'E52'): RV EF error, paired patient bootstrap seed 52 -> qc/e52_summary.txt"""
import numpy as np, pandas as pd
SA = "@OUT_DIR@/qc/"; KB = [1, 2, 3, 5, 8]
out = open(SA + "e52_summary.txt", "w")
def P(*a): print(*a); print(*a, file=out)
rng = np.random.default_rng(52)
def boot(d, n=2000):
    b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]; return d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)
def load(m):
    a = pd.read_csv(f"{SA}review_budget24_e52{m}_perpatient.csv")
    t = pd.read_csv(f"{SA}review_budget24_e48_e52{m}_perpatient.csv")[["model", "patient"] + [f"R_mult_k{k}" for k in KB]].rename(columns=lambda c: c.replace("R_mult", "R_tuned"))
    D = a.merge(t, on=["model", "patient"])
    for tag, nm in (("", "S_max"), ("_e48box", "S_tuned")):
        cand = [""] + (["_rot1"] if m == "m2" else [])
        best = None
        for rs in cand:  # registered: for M&Ms-2 report the orientation that is better FOR THE BASELINE (per cell)
            s = pd.read_csv(f"{SA}review_budget25{tag}_e52{m}{rs}_perpatient.csv")[["model", "patient"] + [f"S_max_k{k}" for k in KB]]
            s = s.rename(columns=lambda c: c.replace("S_max", nm)); s["_o"] = rs or "A"
            best = s if best is None else pd.concat([best, s])
        pick = best.groupby(["model", "_o"])[f"{nm}_k3"].mean().reset_index().sort_values(f"{nm}_k3").drop_duplicates("model")
        P(f"{m} {nm} orientation used: {dict(zip(pick.model, pick._o))}")
        best = best.merge(pick[["model", "_o"]], on=["model", "_o"]).drop(columns="_o")
        D = D.merge(best, on=["model", "patient"])
    D["cell"] = m + ":" + D.model; return D
D = pd.concat([load("m1"), load("m2")], ignore_index=True)
RULES = ["none", "conf_ne", "R_logit", "R_tuned", "S_max", "S_tuned", "ue", "ep", "ep_omit"]
for k in (1, 3, 5):
    P(f"\n== RV EF error, k = {k} (mean per cell)")
    P("cell      n   " + " ".join(f"{r:>8}" for r in RULES))
    for c, g in D.groupby("cell"):
        P(f"{c:8} {len(g):4}  " + " ".join(f"{(g['none'] if r == 'none' else g[f'{r}_k{k}']).mean():8.2f}" for r in RULES))
CMP = [("ep_omit", "conf_ne", "H1"), ("ep_omit", "R_logit", "H2"), ("ep_omit", "S_max", "H2"), ("ep_omit", "R_tuned", "H2 sec"), ("ep_omit", "S_tuned", "H2 sec"),
       ("ep", "ue", "abl"), ("ep_omit", "ep", "abl")]
P("\n== paired differences at k = 3 (negative = first rule better), per cell and pooled over the 4 cells")
for a, b, h in CMP:
    s, n_better, n_worse = [], 0, 0
    for c, g in D.groupby("cell"):
        m, lo, hi = boot((g[f"{a}_k3"] - g[f"{b}_k3"]).values); n_better += hi < 0; n_worse += lo > 0
        s.append(f"{c} {m:+.2f} [{lo:+.2f},{hi:+.2f}]")
    m, lo, hi = boot((D[f"{a}_k3"] - D[f"{b}_k3"]).values)
    v = "holds" if n_better >= 3 and n_worse == 0 else ("partly" if n_better == 2 and n_worse == 0 else "not shown")
    P(f"[{h}] {a} - {b}: better {n_better}/4, worse {n_worse}/4 -> {v}; pooled {m:+.2f} [{lo:+.2f},{hi:+.2f}]\n      " + " | ".join(s))
P("\n== share of patients with RV EF error > 5 points after k = 3")
for r in ["none", "conf_ne", "R_logit", "S_max", "ep_omit"]:
    x = D["none"] if r == "none" else D[f"{r}_k3"]; P(f"  {r:8} {100 * (x > 5).mean():5.1f}%")
