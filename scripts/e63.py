"""E63 (docs/PREREGISTRATION_LOG.md 'E62-E64'): segmentation quality (RV Dice, E62a) vs review gain (E59 rows), G1-G5.
usage: OMP_NUM_THREADS=1 python scripts/e63.py -> qc/e63.txt, qc/e63_rows.csv"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
SA = "@OUT_DIR@/qc/"
out = open(SA + "e63.txt", "w")
def P(*a): print(*a); print(*a, file=out, flush=True)


def cboot(x, a, b, rng, n=2000):
    d = (x[a] - x[b]).groupby(x.cl).agg(["sum", "count"]); s, c = d["sum"].values, d["count"].values
    bs = np.array([(lambda i: s[i].sum() / c[i].sum())(rng.integers(0, len(s), len(s))) for _ in range(n)])
    return s.sum() / c.sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


S = pd.read_csv(SA + "e62_seg.csv"); S = S[S.struct == "RV"]; S["patient"] = S.patient.astype(str)
dq = S.groupby(["mode", "model", "patient"]).dice.mean().rename("rv_dice").reset_index()
D = pd.read_csv(SA + "e59_rows.csv"); D["patient"] = D.patient.astype(str)
O = pd.read_csv(SA + "e53_55_rows.csv")[["mode", "model", "patient", "n_omit"]]; O["patient"] = O.patient.astype(str)
n0 = len(D)
D = D.merge(dq, on=["mode", "model", "patient"], how="left").merge(O, on=["mode", "model", "patient"], how="left")
assert len(D) == n0 and D.rv_dice.notna().all() and D.n_omit.notna().all(), (len(D), n0, D.rv_dice.isna().sum(), D.n_omit.isna().sum())
D["cl"] = D.group + ":" + D.patient
q1, q2 = D.rv_dice.quantile([1 / 3, 2 / 3]).values
D["bin"] = np.where(D.rv_dice < q1, "low", np.where(D.rv_dice < q2, "mid", "high"))
D.to_csv(SA + "e63_rows.csv", index=False)
RULES = ["conf_ne", "R_logit", "S_max", "basal_first", "ep_omit", "oracle"]
P(f"E63: {len(D)} rows (model x patient, G1-G5); RV Dice tertile cut points {q1:.3f}, {q2:.3f}")
P("rows per group x bin:\n" + D.pivot_table(index="group", columns="bin", values="patient", aggfunc="size")[["low", "mid", "high"]].to_string())

P("\n== pooled over G1-G5, RV EF error (points): none and k = 3")
rng = np.random.default_rng(63); verdict = {}
for b in ("low", "mid", "high"):
    x = D[D.bin == b]
    P(f"\n[{b}] n {len(x)}  RV Dice {x.rv_dice.mean():.3f} (range {x.rv_dice.min():.3f}-{x.rv_dice.max():.3f})  rows with >= 1 omitted RV slice {(x.n_omit > 0).mean() * 100:.1f}%")
    P("  none {:.2f} | ".format(x.none_EF.mean()) + " | ".join(f"{r} {x[f'{r}_k3_EF'].mean():.2f}" for r in RULES))
    P("  oracle gap closed: " + " | ".join(f"{r} {(x.none_EF - x[f'{r}_k3_EF']).mean() / (x.none_EF - x['oracle_k3_EF']).mean() * 100:.0f}%" for r in RULES if r != "oracle"))
    P("  reduction none - rule: " + " | ".join(f"{r} {(x.none_EF - x[f'{r}_k3_EF']).mean():.2f}" for r in RULES if r != "oracle"))
    for r in ("conf_ne", "R_logit", "S_max", "basal_first"):
        t = cboot(x, "ep_omit_k3_EF", f"{r}_k3_EF", rng)
        P(f"  ep_omit - {r:11s} {t[0]:+.2f} [{t[1]:+.2f},{t[2]:+.2f}]")
        if r != "basal_first": verdict.setdefault(b, []).append(t[2] < 0)
nb = sum(all(v) for v in verdict.values())
P(f"\nE63 verdict: ep_omit better than conf_ne, R_logit and S_max in {nb}/3 Dice bins -> " +
  ("works for high- and low-quality segmentations" if nb == 3 else "mainly in the " + "/".join(b for b, v in verdict.items() if all(v)) + " bin(s)" if nb == 2 else "quality-dependent"))

P("\n== omission vs no omission inside each bin (pooled), ep_omit - R_logit / S_max / conf_ne")
for b in ("low", "mid", "high"):
    for lab, y in (("omission", D[(D.bin == b) & (D.n_omit > 0)]), ("no omission", D[(D.bin == b) & (D.n_omit == 0)])):
        if len(y) < 20: continue
        P(f"  [{b:4s} {lab:11s} n {len(y):4d}] none {y.none_EF.mean():.2f} ep_omit {y.ep_omit_k3_EF.mean():.2f}  " +
          " | ".join(f"vs {r} {(lambda t: f'{t[0]:+.2f} [{t[1]:+.2f},{t[2]:+.2f}]')(cboot(y, 'ep_omit_k3_EF', f'{r}_k3_EF', rng))}" for r in ("conf_ne", "R_logit", "S_max")))

P("\n== per group x bin (descriptive): none / ep_omit / best of (conf_ne, R_logit, S_max)")
for (g, b), x in D.groupby(["group", "bin"]):
    best = min(("conf_ne", "R_logit", "S_max"), key=lambda r: x[f"{r}_k3_EF"].mean())
    P(f"  {g} {b:4s} n {len(x):4d}  Dice {x.rv_dice.mean():.3f}  none {x.none_EF.mean():.2f}  ep_omit {x.ep_omit_k3_EF.mean():.2f}  best baseline {best} {x[f'{best}_k3_EF'].mean():.2f}")

P("\n== cell level (26 cells): mean RV Dice vs gain")
C = D.groupby(["group", "mode", "model"]).agg(dice=("rv_dice", "mean"), none=("none_EF", "mean"), ep_omit=("ep_omit_k3_EF", "mean"),
                                               conf_ne=("conf_ne_k3_EF", "mean"), R_logit=("R_logit_k3_EF", "mean"), S_max=("S_max_k3_EF", "mean")).reset_index()
C["gain"] = C.none - C.ep_omit; C["margin"] = C[["conf_ne", "R_logit", "S_max"]].min(1) - C.ep_omit
for r in C.sort_values("dice").itertuples():
    P(f"  {r.group} {r.mode:6s} {r.model:3s} Dice {r.dice:.3f}  none {r.none:.2f}  ep_omit {r.ep_omit:.2f}  gain {r.gain:.2f}  margin over best baseline {r.margin:+.2f}")
P(f"  n cells {len(C)}; ep_omit better than the best baseline in {(C.margin > 0).sum()}/{len(C)} cells")
for v in ("gain", "margin"):
    rho, p = spearmanr(C.dice, C[v]); P(f"  Spearman(Dice, {v}) = {rho:+.2f} (p {p:.3f})")
C.to_csv(SA + "e63_cells.csv", index=False)
