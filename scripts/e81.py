"""E81 (docs/PREREGISTRATION_LOG.md 'E81'): relative gain by budget and threshold sensitivity at k = 3, from qc/fig_budget_rows.csv (descriptive, post hoc).
usage: python scripts/e81.py -> qc/e81.txt"""
import numpy as np, pandas as pd
SA = "@OUT_DIR@/qc/"
D = pd.read_csv(SA + "fig_budget_rows.csv"); D["patient"] = D.patient.astype(str)
KS = [1, 2, 3, 4, 5, 6, 8]; UNC = ["conf_ne", "R_logit", "S_max"]; OTH = UNC + ["basal_first", "ue"]
out = open(SA + "e81.txt", "w")
def P(*a): print(*a); print(*a, file=out, flush=True)
GR = sorted(D.group.unique())
def red(x, r, k): return (x["none_EF"] - x[f"{r}_k{k}_EF"]).mean()
P(f"E81: {len(D)} rows. (a) error reduction from no review: ep_omit / other order (mean over groups of the group means)")
P("k   " + " ".join(f"{r:>11s}" for r in UNC + ["best_unc", "basal_first"]) + "   abs margin vs best_unc / basal")
for k in KS:
    gm = {r: np.mean([red(D[D.group == g], r, k) for g in GR]) for r in OTH + ["ep_omit"]}
    bu = max(UNC, key=lambda r: gm[r])
    rat = [gm["ep_omit"] / gm[r] for r in UNC] + [gm["ep_omit"] / gm[bu], gm["ep_omit"] / gm["basal_first"]]
    P(f"{k}   " + " ".join(f"{v:11.2f}" for v in rat) + f"   ({bu}) {gm['ep_omit']-gm[bu]:+.2f} / {gm['ep_omit']-gm['basal_first']:+.2f}; ep_omit removes {gm['ep_omit']:.2f}, oracle {np.mean([red(D[D.group == g], 'oracle', k) for g in GR]):.2f}")
P("\nper group, ratio vs best uncertainty-based order of that group and k (k = 1 / 3 / 8):")
for g in GR:
    x = D[D.group == g]; v = []
    for k in (1, 3, 8):
        bu = max(UNC, key=lambda r: red(x, r, k)); v.append(f"{red(x, 'ep_omit', k) / red(x, bu, k):.2f} ({bu})")
    P(f"  {g}: " + " / ".join(v))
rng = np.random.default_rng(81)
def boot_ratio(k, n=2000):
    # best uncertainty order fixed as chosen on the full data (mean over groups)
    gm = {r: np.mean([red(D[D.group == g], r, k) for g in GR]) for r in UNC}; bu = max(UNC, key=lambda r: gm[r])
    per = {}
    for g in GR:
        x = D[D.group == g]; a = (x["none_EF"] - x[f"ep_omit_k{k}_EF"]).groupby(x.patient).agg(["sum", "count"]); b = (x["none_EF"] - x[f"{bu}_k{k}_EF"]).groupby(x.patient).sum()
        per[g] = (a["sum"].values, b.loc[a.index].values, a["count"].values)
    bs = []
    for _ in range(n):
        na, nb = [], []
        for g in GR:
            sa, sb, c = per[g]; i = rng.integers(0, len(sa), len(sa)); na.append(sa[i].sum() / c[i].sum()); nb.append(sb[i].sum() / c[i].sum())
        bs.append(np.mean(na) / np.mean(nb))
    return bu, np.percentile(bs, 2.5), np.percentile(bs, 97.5)
for k in (1, 3, 8):
    bu, lo, hi = boot_ratio(k); P(f"ratio ep_omit / {bu} at k={k}: CI [{lo:.2f},{hi:.2f}]")
P("\n(b) share of evaluations with RV EF error above a threshold at k = 3 (mean over groups)")
P("threshold " + " ".join(f"{r:>11s}" for r in ["none"] + OTH + ["ep_omit"]))
for t in (3, 5, 8, 10):
    v = [np.mean([(D[D.group == g]["none_EF"] > t).mean() for g in GR])] + [np.mean([(D[D.group == g][f"{r}_k3_EF"] > t).mean() for g in GR]) for r in OTH + ["ep_omit"]]
    lowest = v[-1] <= min(v[1:-1])
    P(f"{t:>9d} " + " ".join(f"{x:11.1%}" for x in v) + f"   ep_omit lowest among non-reference orders: {lowest}")
