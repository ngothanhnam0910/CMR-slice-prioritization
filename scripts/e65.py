"""E65 (docs/PREREGISTRATION_LOG.md 'E65'): phase-balanced (E65a) and paired-position (E65b) selection on top of the ep_omit scores, RV.
usage: OMP_NUM_THREADS=1 python scripts/e65.py -> qc/e65_rows.csv, qc/e65.txt"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = [sys.argv[0], "test"]
import review_budget24 as rb
SA = rb.SA
G = {"test": "G1", "mxT": "G1", "m1": "G2", "mxF1": "G2", "m2A": "G3", "mxA": "G3", "m2B": "G3", "mxB": "G3", "e52m1": "G4", "e52m2": "G5"}
MODES = list(G)
rho = {int(k): v for k, v in json.load(open(rb.RHO)).items()}
KS = [1, 2, 3, 4, 5, 6]


def top(s, k):
    return list(np.argsort(-s, kind="stable")[:k])


def balanced(s, isES, k):
    if k < 2: return top(s, k)
    out, cnt = [], {True: 0, False: 0}
    for i in np.argsort(-s, kind="stable"):
        if cnt[bool(isES[i])] + 1 > k - 1: continue
        out.append(i); cnt[bool(isES[i])] += 1
        if len(out) == k: break
    return out


def paired(s, pos, k):
    units = {}
    for i, p in enumerate(pos): units.setdefault(p, []).append(i)
    order = sorted(units, key=lambda p: (-sum(s[i] for i in units[p]), p))
    out = []
    for p in order:
        if len(out) + len(units[p]) <= k: out += units[p]
        if len(out) == k: break
    return out


rows = []
for mode in MODES:
    rb.MODE = mode; c = rb.cfg(); V, pats = rb.load_all(c)
    for m in V:
        for pt in pats:
            T = rb.patient(V[m][pt], rho)
            if T is None: continue
            Pd, items = T["Pd"], T["items"]; s = T["sc"]["ep_omit"]; isES = T["isES"]
            orig = {ph: np.where(V[m][pt][ph]["keep"])[0] for ph in ("ED", "ES")}
            pos = np.array([orig[ph][z] for ph, z in items])
            r = dict(group=G[mode], mode=mode, model=m, patient=str(pt), none=rb.ef_err(Pd, set()))
            for k in KS:
                for name, sel in (("ep_omit", top(s, k)), ("balanced", balanced(s, isES, k)), ("paired", paired(s, pos, k))):
                    r[f"{name}_k{k}"] = rb.ef_err(Pd, {items[i] for i in sel}); r[f"{name}_k{k}_n"] = len(sel)
            rows.append(r)
    print(mode, "done", flush=True)

D = pd.DataFrame(rows); D.to_csv(SA + "e65_rows.csv", index=False); D["cl"] = D.group + ":" + D.patient
out = open(SA + "e65.txt", "w")
def P(*a): print(*a); print(*a, file=out, flush=True)


def cboot(x, a, b, rng, n=2000):
    d = (x[a] - x[b]).groupby(x.cl).agg(["sum", "count"]); s_, c_ = d["sum"].values, d["count"].values
    bs = np.array([(lambda i: s_[i].sum() / c_[i].sum())(rng.integers(0, len(s_), len(s_))) for _ in range(n)])
    return s_.sum() / c_.sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


rng = np.random.default_rng(65)
P(f"E65: {len(D)} rows, groups {sorted(D.group.unique())}")
P("consistency: ep_omit k=3 equals E59 rows ->", np.allclose(D.sort_values(["mode", "model", "patient"]).ep_omit_k3.values,
  pd.read_csv(SA + "e59_rows.csv").assign(patient=lambda x: x.patient.astype(str)).sort_values(["mode", "model", "patient"]).ep_omit_k3_EF.values))
P("paired: rows where fewer than k images were used (unit did not fit):", {k: int((D[f"paired_k{k}_n"] < k).sum()) for k in KS})
for k in KS:
    P(f"\n== k = {k} images: mean RV EF error per group | pooled; harm = increase > 1 point / pushed from <= 5 to > 5 (pooled %)")
    for name in ("ep_omit", "balanced", "paired"):
        col = f"{name}_k{k}"; inc = (D[col] - D.none) > 1; push = (D.none <= 5) & (D[col] > 5)
        P(f"  {name:9s} " + " ".join(f"{g} {x[col].mean():.2f}" for g, x in D.groupby("group")) + f" | pooled {D[col].mean():.2f} | harm {inc.mean() * 100:4.1f}% / {push.mean() * 100:4.1f}%")
    for name in ("balanced", "paired"):
        ts = [cboot(x, f"{name}_k{k}", f"ep_omit_k{k}", rng) for g, x in D.groupby("group")]
        P(f"  {name} - ep_omit: " + " | ".join(f"{g} {t[0]:+.2f} [{t[1]:+.2f},{t[2]:+.2f}]" for g, t in zip(sorted(D.group.unique()), ts))
          + f"  -> worse (CI above 0) in {sum(t[1] > 0 for t in ts)}/5, better in {sum(t[2] < 0 for t in ts)}/5")
P("\n== by error before review (pooled), increase > 1 point rate at the primary budgets")
D["b"] = pd.cut(D.none, [-1, 2, 5, 1e9], labels=["<2", "2-5", ">5"])
for col in ("ep_omit_k3", "balanced_k3", "ep_omit_k4", "paired_k4", "ep_omit_k6", "paired_k6"):
    inc = (D[col] - D.none) > 1
    P(f"  {col:12s} " + " | ".join(f"{b} {inc[D.b == b].mean() * 100:4.1f}%" for b in ["<2", "2-5", ">5"]))
