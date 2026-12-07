# E70 (post hoc): ep_omit vs basal_first at k = 1 and on the > 5-point share at k = 3; cluster bootstrap over group:subject
import numpy as np, pandas as pd
QC = "@OUT_DIR@/qc/"
d = pd.read_csv(QC + "e59_rows.csv"); d["cl"] = d.group + ":" + d.patient
d["dk1"] = d.ep_omit_k1_EF - d.basal_first_k1_EF
d["d5"] = (d.ep_omit_k3_EF > 5).astype(float) - (d.basal_first_k3_EF > 5).astype(float)
rng = np.random.default_rng(70); B = 2000; out = []
def boot(x, col):
    g = x.groupby("cl")[col].agg(["sum", "count"]); s, c = g["sum"].values, g["count"].values; n = len(g)
    est = s.sum() / c.sum(); bs = np.empty(B)
    for b in range(B):
        i = rng.integers(0, n, n); bs[b] = s[i].sum() / c[i].sum()
    p = min(1.0, 2 * min((bs >= 0).mean(), (bs <= 0).mean())); p = max(p, 1 / B)
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5), p, bs
def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, (m - r) * ps[i]); adj[i] = min(1, run)
    return adj
for col, lab, scale in (("dk1", "(a) EF error k=1, ep_omit - basal_first (points)", 1), ("d5", "(b) share > 5 points at k=3, ep_omit - basal_first (percentage points)", 100)):
    print(lab); res = {}; allbs = []
    for g, x in d.groupby("group"):
        e, lo, hi, p, bs = boot(x, col); res[g] = (e, lo, hi, p); allbs.append(bs)
    adj = holm(np.array([res[g][3] for g in res]))
    for (g, (e, lo, hi, p)), a in zip(res.items(), adj):
        a_ = d[d.group == g]
        extra = f"ep_omit {a_.ep_omit_k1_EF.mean():.2f} basal_first {a_.basal_first_k1_EF.mean():.2f}" if col == "dk1" else f"ep_omit {100*(a_.ep_omit_k3_EF>5).mean():.1f}% basal_first {100*(a_.basal_first_k3_EF>5).mean():.1f}%"
        print(f"  {g} {extra} | diff {scale*e:+.2f} [{scale*lo:+.2f},{scale*hi:+.2f}] raw p {p:.4f} Holm(5) p {a:.4f}")
    # mean over groups: groups are independent clusters, so combine bootstrap draws
    m = np.mean(allbs, axis=0); est = np.mean([res[g][0] for g in res])
    print(f"  mean over 5 groups {scale*est:+.2f} [{scale*np.percentile(m,2.5):+.2f},{scale*np.percentile(m,97.5):+.2f}]")
