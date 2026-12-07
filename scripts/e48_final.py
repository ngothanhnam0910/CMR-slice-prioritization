"""E48 verdicts (T1 tuned Ruckli, T2 tuned Sander; seed 48 on per-patient RV EF errors) and the F3 in-domain / shifted-domain breakdown of E45-E49 (k = 3, RV EF).
usage: python scripts/e48_final.py -> @OUT_DIR@/qc/e48_final.txt"""
import json
import numpy as np, pandas as pd
SA = "@OUT_DIR@/qc/"
MODES = ["test", "mxT", "m1", "mxF1", "m2A", "mxA", "m2B", "mxB"]; KB = [1, 2, 3, 5, 8]
out = open(SA + "e48_final.txt", "w")
def P(*a): print(*a, flush=True); print(*a, file=out, flush=True)
v = lambda n: "supported" if n >= 19 else ("partly" if n >= 14 else "not supported")
rng = np.random.default_rng(48)
def boot(d, n=2000):
    b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)

rs = json.load(open(SA + "e48_ruckli_selected.json")); ss = json.load(open(SA + "e48_sander_selected.json"))
P(f"selected on the pool: Ruckli dilation {rs['dil']} {rs['rule']} (pool {rs['pool_error']:.3f}); Sander {ss['tag']} {ss['rule']} (pool {ss['pool_error']:.3f})")
src = {"T1": (lambda m: f"{SA}review_budget24_e48_{m}_perpatient.csv", rs["rule"]), "T2": (lambda m: f"{SA}review_budget25{ss['tag']}_{m}_perpatient.csv", ss["rule"])}
rows = []
for crit, (fn, rule) in src.items():
    for m in MODES:
        d = pd.read_csv(fn(m))
        for mod, g in d.groupby("model"):
            r = dict(crit=crit, cell=f"{m}:{mod}", domain="ACDC test" if m in ("test", "mxT") else "M&Ms")
            for k in KB:
                r[f"base_k{k}"] = g[f"{rule}_k{k}"].mean(); r[f"ours_k{k}"] = g[f"ep_omit_k{k}"].mean()
                r[f"d_k{k}"], r[f"lo_k{k}"], r[f"hi_k{k}"] = boot((g[f"ep_omit_k{k}"] - g[f"{rule}_k{k}"]).values)
            rows.append(r)
D = pd.DataFrame(rows); D.to_csv(SA + "e48_final_cells.csv", index=False)
for crit, (fn, rule) in src.items():
    s = D[D.crit == crit]
    P(f"\n== {crit}: ep_omit vs tuned {'Ruckli' if crit == 'T1' else 'Sander'} ({rule}), RV EF, 22 cells")
    P("  mean error tuned baseline: " + " ".join(f"k={k} {s[f'base_k{k}'].mean():.2f}" for k in KB))
    P("  mean error ep_omit:        " + " ".join(f"k={k} {s[f'ours_k{k}'].mean():.2f}" for k in KB))
    P("  difference (better/worse): " + " | ".join(f"k={k} {s[f'd_k{k}'].mean():+.2f} ({int((s[f'hi_k{k}'] < 0).sum())}/{int((s[f'lo_k{k}'] > 0).sum())})" for k in KB))
    b = int((s["hi_k3"] < 0).sum()); w = int((s["lo_k3"] > 0).sum()); P(f"  verdict {crit} (k = 3): better {b}/22, worse {w} -> {v(b)}")

# F3 breakdown
P("\n== F3: k = 3, RV EF, in-domain (4 ACDC test cells) vs shifted domain (18 M&Ms cells): mean difference, cells better / worse")
def cells_csv(stem):
    return pd.concat([pd.read_csv(f"{SA}{stem}_{m}_cells.csv").assign(mode=m) for m in MODES], ignore_index=True)
items = [("E45 A1 ep - ue", cells_csv("review_budget24"), "EF_ep-ue_k3"), ("E45 A2 ep_omit - ep", cells_csv("review_budget24"), "EF_ep_omit-ep_k3"),
         ("E46 R1 ep_omit - R_logit", cells_csv("review_budget24"), "EF_ep_omit-R_logit_k3"), ("E46 R2 ep - R_logit", cells_csv("review_budget24"), "EF_ep-R_logit_k3"),
         ("E47 S1 ep_omit - S_max", cells_csv("review_budget25"), "EF_ep_omit-S_max_k3"),
         ("E49 C1 W3 - W2", cells_csv("review_budget26"), "EF_W3-W2_k3"), ("E49 C2 W3 - W1", cells_csv("review_budget26"), "EF_W3-W1_k3")]
for name, C, col in items:
    s_ = []
    for dom, sel in (("ACDC test", C["mode"].isin(["test", "mxT"])), ("M&Ms", ~C["mode"].isin(["test", "mxT"]))):
        g = C[sel]; s_.append(f"{dom}: {g[col].mean():+.2f} ({int((g[col + '_hi'] < 0).sum())}/{int((g[col + '_lo'] > 0).sum())} of {len(g)})")
    P(f"  {name:28s} " + " | ".join(s_))
for crit in ("T1", "T2"):
    s_ = []
    for dom in ("ACDC test", "M&Ms"):
        g = D[(D.crit == crit) & (D.domain == dom)]; s_.append(f"{dom}: {g['d_k3'].mean():+.2f} ({int((g['hi_k3'] < 0).sum())}/{int((g['lo_k3'] > 0).sum())} of {len(g)})")
    P(f"  E48 {crit} ep_omit - tuned      " + " | ".join(s_))
