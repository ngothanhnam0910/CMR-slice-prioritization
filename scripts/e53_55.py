"""E53 per-dataset stability, E54 omission subgroup, E55 RV pathology (docs/PREREGISTRATION_LOG.md 'E53-E56') -> qc/e53_55.txt"""
import numpy as np, pandas as pd
SA = "@OUT_DIR@/qc/"
out = open(SA + "e53_55.txt", "w")
def P(*a): print(*a, flush=True); print(*a, file=out, flush=True)
G = {"G1 ACDC test": ["test", "mxT"], "G2 M&Ms-1 (ACDC-trained)": ["m1", "mxF1"], "G3 M&Ms-2 (ACDC-trained)": ["m2A", "mxA", "m2B", "mxB"],
     "G4 M&Ms-1 (target-trained)": ["e52m1"], "G5 M&Ms-2 (target-trained)": ["e52m2"]}
def load(m):
    a = pd.read_csv(f"{SA}review_budget24_{m}_perpatient.csv")[["model", "patient", "none", "conf_ne_k3", "ue_k3", "ep_k3", "ep_omit_k3", "R_logit_k3"]]
    s = pd.read_csv(f"{SA}review_budget25_{m}_perpatient.csv")[["model", "patient", "S_max_k3"]]
    o = pd.read_csv(f"{SA}review_budget27_{m}_perpatient.csv")[["model", "patient", "n_omit"]]
    d = a.merge(s, on=["model", "patient"]).merge(o, on=["model", "patient"]); d["mode"] = m; return d
D = pd.concat([load(m).assign(group=g) for g, ms in G.items() for m in ms], ignore_index=True)
D["patient"] = D.patient.astype(str)
man2 = pd.read_csv("@MNMS2_DIR@/nnunet/manifest.csv").drop_duplicates("code").set_index("code")
D["rvd"] = D.patient.map(man2.RVdisease); D["dx"] = D.patient.map(man2.DISEASE)
rng = np.random.default_rng(53)
def cboot(g, a, b, n=2000):
    d = (g[a] - g[b]).groupby(g.patient).agg(["sum", "count"]); s, c = d["sum"].values, d["count"].values
    bs = []
    for _ in range(n):
        i = rng.integers(0, len(s), len(s)); bs.append(s[i].sum() / c[i].sum())
    return s.sum() / c.sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
f = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f},{t[2]:+.2f}]"
CMP = [("ep_omit_k3", "conf_ne_k3"), ("ep_omit_k3", "R_logit_k3"), ("ep_omit_k3", "S_max_k3"), ("ep_k3", "ue_k3"), ("ep_omit_k3", "ep_k3")]
P("== E53 per-dataset RV EF error at k = 3 (mean over rows) and paired differences, cluster bootstrap over subjects")
nb = {c: 0 for c in CMP[:3]}
for g, x in D.groupby("group", sort=False):
    P(f"\n{g}: {len(x)} rows, {x.patient.nunique()} subjects | none {x.none.mean():.2f} conf_ne {x.conf_ne_k3.mean():.2f} R_logit {x.R_logit_k3.mean():.2f} S_max {x.S_max_k3.mean():.2f} ue {x.ue_k3.mean():.2f} ep {x.ep_k3.mean():.2f} ep_omit {x.ep_omit_k3.mean():.2f}")
    for a, b in CMP:
        t = cboot(x, a, b); P(f"   {a[:-3]} - {b[:-3]}: {f(t)}")
        if (a, b) in nb and t[2] < 0: nb[(a, b)] += 1
for c, n in nb.items():
    P(f"E53 verdict {c[0][:-3]} vs {c[1][:-3]}: better in {n}/5 groups -> " + ("stable across datasets" if n == 5 else "mostly" if n == 4 else "not stable"))
P("\n== E54 omission subgroup (GT-defined: >= 1 omitted RV slice)")
ok = 0
for g, x in D.groupby("group", sort=False):
    for lab, y in (("with omission", x[x.n_omit > 0]), ("without", x[x.n_omit == 0])):
        r = [cboot(y, "ep_omit_k3", b) for b in ("ep_k3", "R_logit_k3", "S_max_k3")]
        P(f"{g:28} {lab:14} n={len(y):5} ({100 * len(y) / len(x):4.1f}%)  ep_omit-ep {f(r[0])}  -R_logit {f(r[1])}  -S_max {f(r[2])}")
        if lab == "with omission" and r[0][2] < 0: ok += 1
P(f"E54 verdict: ep_omit - ep below 0 in the omission subgroup of {ok}/5 groups -> " + ("omission handling helps where omissions exist" if ok == 5 else "not in all groups"))
P("\n== E55 RV pathology, M&Ms-2 (RVdisease = True)")
for g in ("G5 M&Ms-2 (target-trained)", "G3 M&Ms-2 (ACDC-trained)"):
    x = D[(D.group == g) & (D.rvd == True)]
    r = [cboot(x, "ep_omit_k3", b) for b in ("conf_ne_k3", "R_logit_k3", "S_max_k3")]
    P(f"{g}: {x.patient.nunique()} RV-disease subjects, {len(x)} rows | none {x.none.mean():.2f} conf_ne {x.conf_ne_k3.mean():.2f} R_logit {x.R_logit_k3.mean():.2f} S_max {x.S_max_k3.mean():.2f} ep_omit {x.ep_omit_k3.mean():.2f}")
    P(f"   ep_omit - conf_ne {f(r[0])}  - R_logit {f(r[1])}  - S_max {f(r[2])}" + ("  -> holds in RV disease" if g.startswith("G5") and all(t[2] < 0 for t in r) else ""))
    P("   per diagnosis (subjects; none / conf_ne / R_logit / S_max / ep_omit): " + "; ".join(
        f"{dx} ({y.patient.nunique()}) {y.none.mean():.1f}/{y.conf_ne_k3.mean():.1f}/{y.R_logit_k3.mean():.1f}/{y.S_max_k3.mean():.1f}/{y.ep_omit_k3.mean():.1f}" for dx, y in D[D.group == g].groupby("dx")))
D.to_csv(SA + "e53_55_rows.csv", index=False)
