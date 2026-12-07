"""E67 (docs/PREREGISTRATION_LOG.md 'E67'): vendor and diagnosis subgroups for the final rule, from e59_rows.csv (nothing re-run).
usage: python scripts/e67.py -> qc/e67.txt, qc/e67_subgroups.csv, qc/e67_population.csv"""
import numpy as np, pandas as pd
SA = "@OUT_DIR@/qc/"
out = open(SA + "e67.txt", "w")
def P(*a): print(*a); print(*a, file=out, flush=True)

D = pd.read_csv(SA + "e59_rows.csv"); D["patient"] = D.patient.astype(str)
m1 = pd.read_csv("@MNMS1_DIR@/nnunet/manifest.csv").drop_duplicates("code")
m2 = pd.read_csv("@MNMS2_DIR@/nnunet/manifest.csv").drop_duplicates("code")
ac = pd.read_csv("@OUT_DIR@/ftest_def2d_s1_npz_test/cases.csv").drop_duplicates("patient")
VN = {"SIEMENS": "Siemens", "Philips Medical Systems": "Philips", "GE MEDICAL SYSTEMS": "GE"}
info = {}
for r in m1.itertuples(): info[("M1", str(r.code))] = (r.VendorName, r.Pathology)
for r in m2.itertuples(): info[("M2", str(r.code))] = (VN.get(r.VENDOR, r.VENDOR), r.DISEASE)
for r in ac.itertuples(): info[("AC", str(r.patient))] = ("Siemens", r.group)   # ACDC: single centre (Dijon), Siemens scanners
ds = {"G1": "AC", "G2": "M1", "G3": "M2", "G4": "M1", "G5": "M2"}
D["vendor"] = [info[(ds[g], p)][0] for g, p in zip(D.group, D.patient)]
D["diagnosis"] = [info[(ds[g], p)][1] for g, p in zip(D.group, D.patient)]
D["cl"] = D.group + ":" + D.patient

# population table (subjects)
pop = D.drop_duplicates(["group", "patient"]).groupby(["group", "vendor", "diagnosis"]).size().rename("subjects").reset_index()
pop.to_csv(SA + "e67_population.csv", index=False)
P("== population (subjects per group): vendor | diagnosis")
for g, x in D.drop_duplicates(["group", "patient"]).groupby("group"):
    P(f"  {g} n {len(x)} | vendor {x.vendor.value_counts().to_dict()} | diagnosis {x.diagnosis.value_counts().to_dict()}")


def cboot(x, a, b, rng, n=2000):
    d = (x[a] - x[b]).groupby(x.cl).agg(["sum", "count"]); s, c = d["sum"].values, d["count"].values
    bs = np.array([(lambda i: s[i].sum() / c[i].sum())(rng.integers(0, len(s), len(s))) for _ in range(n)])
    return s.sum() / c.sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


rng = np.random.default_rng(67); rows = []
B = ("conf_ne", "R_logit", "S_max")
P("\n== subgroups: subjects, mean RV EF error k=3 (none / conf / Ruckli / Sander / basal / ours), ours - baseline [CI]")
for g in ("G1", "G2", "G3", "G4", "G5"):
    for fac in (("diagnosis",) if g == "G1" else ("vendor", "diagnosis")):
        for lev, x in D[D.group == g].groupby(fac):
            ns = x.patient.nunique(); r = dict(group=g, factor=fac, level=lev, subjects=ns, rows=len(x), none=x.none_EF.mean())
            for k in ("conf_ne", "R_logit", "S_max", "basal_first", "ep_omit"): r[k] = x[f"{k}_k3_EF"].mean()
            if ns >= 10:
                for b in B:
                    t = cboot(x, "ep_omit_k3_EF", f"{b}_k3_EF", rng); r[f"d_{b}"], r[f"lo_{b}"], r[f"hi_{b}"] = t
            rows.append(r)
            ds_ = " | ".join(f"{b} {r[f'd_{b}']:+.2f} [{r[f'lo_{b}']:+.2f},{r[f'hi_{b}']:+.2f}]" for b in B) if ns >= 10 else "(not tested, < 10 subjects)"
            P(f"  {g} {fac:9s} {str(lev):8s} n {ns:3d} | {r['none']:.2f} / {r['conf_ne']:.2f} / {r['R_logit']:.2f} / {r['S_max']:.2f} / {r['basal_first']:.2f} / {r['ep_omit']:.2f} | {ds_}")
S = pd.DataFrame(rows); S.to_csv(SA + "e67_subgroups.csv", index=False)
T = S[S.subjects >= 10]; cells = [(r, b) for r in T.itertuples() for b in B]
worse = [(r.group, r.factor, r.level, b) for r, b in cells if getattr(r, f"lo_{b}") > 0]
neg = sum(getattr(r, f"d_{b}") < 0 for r, b in cells); sig = sum(getattr(r, f"hi_{b}") < 0 for r, b in cells)
P(f"\ntested subgroups {len(T)}, cells {len(cells)}; point estimate < 0 in {neg} ({neg / len(cells) * 100:.0f}%); CI below 0 in {sig} ({sig / len(cells) * 100:.0f}%); significantly worse: {worse if worse else 'none'}")
for b in B:
    P(f"  vs {b}: CI below 0 in {sum(T[f'hi_{b}'] < 0)}/{len(T)}, point < 0 in {sum(T[f'd_{b}'] < 0)}/{len(T)}, worse {sum(T[f'lo_{b}'] > 0)}")
P("E67 verdict: " + ("consistent across subgroups" if not worse and neg / len(cells) >= 0.9 else "NOT consistent"))
