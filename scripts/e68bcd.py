"""E68b-e (docs/PREREGISTRATION_LOG.md 'E68'): post-hoc checks from existing rows (nothing re-run).
usage: python scripts/e68bcd.py -> qc/e68bcd.txt, qc/e68c_subgroups.csv"""
import numpy as np, pandas as pd
SA = "@OUT_DIR@/qc/"
out = open(SA + "e68bcd.txt", "w")
def P(*a): print(*a); print(*a, file=out, flush=True)


def cboot(x, a, b, rng, cl="cl", n=2000):
    d = (x[a] - x[b]).groupby(x[cl]).agg(["sum", "count"]); s, c = d["sum"].values, d["count"].values
    bs = np.array([(lambda i: s[i].sum() / c[i].sum())(rng.integers(0, len(s), len(s))) for _ in range(n)])
    pt = s.sum() / c.sum(); p = min(1.0, 2 * min((bs >= 0).mean(), (bs <= 0).mean()) + 1 / n)
    return pt, np.percentile(bs, 2.5), np.percentile(bs, 97.5), p
f = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f},{t[2]:+.2f}]"
B4 = ("conf_ne", "R_logit", "S_max", "basal_first")
DS = {"G1": "AC", "G2": "M1", "G3": "M2", "G4": "M1", "G5": "M2"}

# ---- E68b: Dice tertiles with subject-level clusters (dataset:subject)
D = pd.read_csv(SA + "e63_rows.csv"); D["patient"] = D.patient.astype(str)
D["cl"] = D.group + ":" + D.patient; D["cls"] = D.group.map(DS) + ":" + D.patient
P(f"E68b: {len(D)} rows; clusters group:subject {D.cl.nunique()}, dataset:subject {D.cls.nunique()} (M&Ms-1/M&Ms-2 overlap of 195 not mappable)")
rng = np.random.default_rng(68)
for b in ("low", "mid", "high"):
    x = D[D.bin == b]
    P(f"[{b}] n {len(x)}  none {x.none_EF.mean():.2f} ep_omit {x.ep_omit_k3_EF.mean():.2f} basal_first {x.basal_first_k3_EF.mean():.2f}  omission {(x.n_omit > 0).mean() * 100:.0f}%")
    for r in B4:
        P(f"   ep_omit - {r:11s} group:subject {f(cboot(x, 'ep_omit_k3_EF', f'{r}_k3_EF', rng))}   dataset:subject {f(cboot(x, 'ep_omit_k3_EF', f'{r}_k3_EF', rng, 'cls'))}")

# ---- E68c(i): Holm over 20 (15 of E59d reproduced with seed 53, + basal_first with seed 68)
E = pd.read_csv(SA + "e59_rows.csv"); E["patient"] = E.patient.astype(str); E["cl"] = E.group + ":" + E.patient
rng53 = np.random.default_rng(53); res = []
for g, x in E.groupby("group"):
    for b in ("conf_ne", "R_logit", "S_max"): res.append((g, b) + cboot(x, "ep_omit_k3_EF", f"{b}_k3_EF", rng53))
rng = np.random.default_rng(68)
for g, x in E.groupby("group"): res.append((g, "basal_first") + cboot(x, "ep_omit_k3_EF", "basal_first_k3_EF", rng))
res.sort(key=lambda t: t[5]); m_ = len(res); adj, run = [], 0
for i, t in enumerate(res): run = max(run, min(1, (m_ - i) * t[5])); adj.append(run)
P(f"\nE68c(i) Holm over {m_} comparisons (post hoc family)")
for t, a in zip(res, adj): P(f"  {t[0]} vs {t[1]:11s} {f(t[2:5])}  raw p {t[5]:.4f}  Holm p {a:.4f}  {'significant' if a < 0.05 else 'NOT significant'}")
P(f"  largest adjusted p among the original 15: {max(a for t, a in zip(res, adj) if t[1] != 'basal_first'):.4f}")

# ---- E68c(ii): subgroups vs basal_first (E67 definitions)
m1 = pd.read_csv("@MNMS1_DIR@/nnunet/manifest.csv").drop_duplicates("code")
m2 = pd.read_csv("@MNMS2_DIR@/nnunet/manifest.csv").drop_duplicates("code")
ac = pd.read_csv("@OUT_DIR@/ftest_def2d_s1_npz_test/cases.csv").drop_duplicates("patient")
VN = {"SIEMENS": "Siemens", "Philips Medical Systems": "Philips", "GE MEDICAL SYSTEMS": "GE"}
info = {}
for r in m1.itertuples(): info[("M1", str(r.code))] = (r.VendorName, r.Pathology)
for r in m2.itertuples(): info[("M2", str(r.code))] = (VN.get(r.VENDOR, r.VENDOR), r.DISEASE)
for r in ac.itertuples(): info[("AC", str(r.patient))] = ("Siemens", r.group)
E["vendor"] = [info[(DS[g], p)][0] for g, p in zip(E.group, E.patient)]
E["diagnosis"] = [info[(DS[g], p)][1] for g, p in zip(E.group, E.patient)]
rows = []; rng = np.random.default_rng(68)
for g in ("G1", "G2", "G3", "G4", "G5"):
    for fac in (("diagnosis",) if g == "G1" else ("vendor", "diagnosis")):
        for lev, x in E[E.group == g].groupby(fac):
            if x.patient.nunique() < 10: continue
            t = cboot(x, "ep_omit_k3_EF", "basal_first_k3_EF", rng)
            rows.append(dict(group=g, factor=fac, level=lev, subjects=x.patient.nunique(), d_basal_first=t[0], lo_basal_first=t[1], hi_basal_first=t[2]))
S = pd.DataFrame(rows); S.to_csv(SA + "e68c_subgroups.csv", index=False)
P(f"\nE68c(ii) subgroups vs basal_first: tested {len(S)}; point < 0 in {(S.d_basal_first < 0).sum()}; CI below 0 in {(S.hi_basal_first < 0).sum()}; significantly worse in {(S.lo_basal_first > 0).sum()}")
for r in S[S.lo_basal_first > 0].itertuples(): P(f"   worse: {r.group} {r.factor} {r.level} n {r.subjects} {r.d_basal_first:+.2f} [{r.lo_basal_first:+.2f},{r.hi_basal_first:+.2f}]")
for r in S[(S.d_basal_first >= 0) & (S.lo_basal_first <= 0)].itertuples(): P(f"   point >= 0 (tied): {r.group} {r.factor} {r.level} n {r.subjects} {r.d_basal_first:+.2f} [{r.lo_basal_first:+.2f},{r.hi_basal_first:+.2f}]")

# ---- E68d: G3 per orientation
P("\nE68d G3 per orientation, ep_omit - baseline (cluster over subjects)")
G3 = E[E.group == "G3"].copy(); G3["orient"] = G3["mode"].map({"m2A": "A", "mxA": "A", "m2B": "B", "mxB": "B"})
rng = np.random.default_rng(68)
for o, x in G3.groupby("orient"):
    P(f"  orientation {o}: rows {len(x)} none {x.none_EF.mean():.2f} ep_omit {x.ep_omit_k3_EF.mean():.2f} | " + " | ".join(f"{b} {x[f'{b}_k3_EF'].mean():.2f} {f(cboot(x, 'ep_omit_k3_EF', f'{b}_k3_EF', rng))}" for b in B4))
