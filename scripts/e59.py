"""E59 (RV, simple baselines / secondary endpoints / oracle gap / Holm) and E60 (RB24_CLS=3: LV generality). docs/PREREGISTRATION_LOG.md 'E59-E61'.
usage: OMP_NUM_THREADS=1 python scripts/e59.py            -> qc/e59_rows.csv, qc/e59.txt
       RB24_CLS=3 OMP_NUM_THREADS=1 python scripts/e59.py -> qc/e60_rows.csv, qc/e60.txt
       E59_MODES=e61m1,e61m2 E59_OUT=e61 ...              -> E61 cells (G6 / G7)"""
import os, sys, json, pickle
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = [sys.argv[0], "test"]
import review_budget24 as rb
SA = rb.SA; K = 3; KS = [1, 3]
CLS = int(os.environ.get("RB24_CLS", "1")); LV = CLS == 3
OUT = os.environ.get("E59_OUT", "e60" if LV else "e59")
G = {"test": "G1", "mxT": "G1", "m1": "G2", "mxF1": "G2", "m2A": "G3", "mxA": "G3", "m2B": "G3", "mxB": "G3", "e52m1": "G4", "e52m2": "G5", "e61m1": "G6", "e61m2": "G7"}
MODES = os.environ.get("E59_MODES", "test,mxT,m1,mxF1,m2A,mxA,m2B,mxB,e52m1,e52m2").split(",")
rho = {int(k): v for k, v in json.load(open(rb.RHO)).items()}; th = json.load(open(rb.LOGIT))
NR = 20


def apply(Pd, fixed):
    out = {}
    for ph, d in Pd.items():
        arr = d["pa"].copy()
        for (p2, z) in fixed:
            if p2 == ph: arr[z] = d["ga"][z]
        out[ph] = arr
    return out


def metrics(Pd, fixed):
    A = apply(Pd, fixed); v = {ph: A[ph].sum() * Pd[ph]["sz"] / 1000 for ph in Pd}; g = {ph: Pd[ph]["ga"].sum() * Pd[ph]["sz"] / 1000 for ph in Pd}
    return dict(EF=abs(rb.ef(v["ED"], v["ES"]) - rb.ef(g["ED"], g["ES"])), EDV=abs(v["ED"] - g["ED"]) / max(g["ED"], 1e-6) * 100,
                ESV=abs(v["ES"] - g["ES"]) / max(g["ES"], 1e-6) * 100, AREA=sum(np.abs(A[ph] - Pd[ph]["ga"]).sum() * Pd[ph]["sz"] / 1000 for ph in Pd))


def basal_dist(Pd, key):
    """distance (in kept slices) from the basal end; basal end = half of the kept ED range with more <key> RV/LV volume"""
    a = Pd["ED"][key]; Z = len(a); first = a[: Z // 2].sum() >= a[Z - Z // 2:].sum()
    return {ph: (np.arange(len(Pd[ph]["pa"])) if first else np.arange(len(Pd[ph]["pa"]))[::-1]).astype(float) for ph in Pd}, first


rows = []
for mode in MODES:
    rb.MODE = mode
    c = rb.cfg()
    V, pats = rb.load_all(c)
    S = None
    if not LV:
        try: S = pickle.load(open(f"{SA}e47_sander_{mode}.pkl", "rb"))
        except FileNotFoundError: print("no Sander pkl for", mode)
    rng = np.random.default_rng(59)
    for m in V:
        for pt in pats:
            T = rb.patient(V[m][pt], rho)
            if T is None: continue
            Pd, items = T["Pd"], T["items"]; n = len(items)
            col = lambda key: np.array([Pd[ph][key][z] for ph, z in items])
            sz = np.array([Pd[ph]["sz"] for ph, z in items]) / 1000
            V0 = {ph: Pd[ph]["pa"].sum() * Pd[ph]["sz"] / 1000 for ph in Pd}
            wph = np.array([(100 * V0["ES"] / V0["ED"] ** 2) if ph == "ED" else 100 / V0["ED"] for ph, z in items])
            o = col("ueo") - col("ue")  # > 0 only where the omission term exceeds ue
            om = np.where(o > 0, col("ueo"), 0.0)
            pa = col("pa"); isES = np.array([ph == "ES" for ph, z in items])
            bd, first = basal_dist(Pd, "pa"); _, first_gt = basal_dist(Pd, "ga")
            dist = np.array([bd[ph][z] for ph, z in items])
            sc = {"conf_ne": T["sc"]["conf_ne"], "ue": T["sc"]["ue"], "ep": T["sc"]["ep"],
                  "area": pa * sz, "ep_area": wph * pa * sz,
                  "basal_first": -(dist * 2 + (~isES)), "ES_basal": -(dist + (~isES) * 1000),
                  "sum_entropy": np.nan_to_num(T["Ur"]) * col("ra")}
            if not LV:
                sc["ep_omit"] = T["sc"]["ep_omit"]; sc["ep_area_omit"] = wph * np.maximum(pa, om) * sz
                sc["R_logit"] = rb.risk(T, th["theta"], th["mu"], th["sd"])
                if S is not None: sc["S_max"] = np.concatenate([S[(m, V[m][pt][ph]["case"])][0][V[m][pt][ph]["keep"]] for ph in ("ED", "ES")])
            r = dict(group=G[mode], mode=mode, model=m, patient=str(pt), basal_agree=first == first_gt)
            for k_, v_ in metrics(Pd, set()).items(): r[f"none_{k_}"] = v_
            for rule, s in sc.items():
                order = np.argsort(-s, kind="stable")
                for k in KS:
                    for k_, v_ in metrics(Pd, {items[i] for i in order[:k]}).items(): r[f"{rule}_k{k}_{k_}"] = v_
            for k in KS:
                acc = {}
                for _ in range(NR):
                    for k_, v_ in metrics(Pd, {items[i] for i in rng.choice(n, min(k, n), replace=False)}).items(): acc[k_] = acc.get(k_, 0) + v_ / NR
                for k_, v_ in acc.items(): r[f"random_k{k}_{k_}"] = v_
                fixed = set()
                for _ in range(min(k, n)):
                    best = min((i for i in range(n) if items[i] not in fixed), key=lambda i: rb.ef_err(Pd, fixed | {items[i]}))
                    fixed.add(items[best])
                for k_, v_ in metrics(Pd, fixed).items(): r[f"oracle_k{k}_{k_}"] = v_
            rows.append(r)
    print(mode, "done", flush=True)

D = pd.DataFrame(rows); D.to_csv(f"{SA}{OUT}_rows.csv", index=False); D["cl"] = D.group + ":" + D.patient
out = open(f"{SA}{OUT}.txt", "w")
def P(*a): print(*a); print(*a, file=out, flush=True)


def cboot(x, a, b, rng, n=2000):
    d = (x[a] - x[b]).groupby(x.cl).agg(["sum", "count"]); s, c = d["sum"].values, d["count"].values
    bs = np.array([(lambda i: s[i].sum() / c[i].sum())(rng.integers(0, len(s), len(s))) for _ in range(n)])
    pt = s.sum() / c.sum(); p = min(1.0, 2 * min((bs >= 0).mean(), (bs <= 0).mean()) + 1 / n)
    return pt, np.percentile(bs, 2.5), np.percentile(bs, 97.5), p


f = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f},{t[2]:+.2f}]"
REF = "ep" if LV else "ep_omit"
rules = [c_[:-6] for c_ in D.columns if c_.endswith("_k3_EF")]
P(f"{OUT}: class {'LV' if LV else 'RV'}; rows {len(D)}; groups {sorted(D.group.unique())}; basal-end agreement prediction vs reference {D.basal_agree.mean():.3f}")
for k in KS:
    P(f"\n== mean {'LV' if LV else 'RV'} EF error, k = {k} (group means)")
    P("rule            " + " ".join(f"{g:>6s}" for g in sorted(D.group.unique())) + "   mean")
    for rule in ["none"] + rules:
        colname = "none_EF" if rule == "none" else f"{rule}_k{k}_EF"
        gm = D.groupby("group")[colname].mean(); P(f"{rule:15s} " + " ".join(f"{v:6.2f}" for v in gm.values) + f" {gm.mean():6.2f}")
rng = np.random.default_rng(59)
P(f"\n== {REF} - rule, EF k = 3, cluster bootstrap CI (E59a / E60)")
win = {}
for rule in rules:
    if rule == REF: continue
    s_ = []
    for g, x in D.groupby("group"):
        t = cboot(x, f"{REF}_k3_EF", f"{rule}_k3_EF", rng); s_.append(f"{g} {f(t)}"); win.setdefault(rule, []).append(t)
    P(f"{rule:13s}: " + " | ".join(s_))
P("\ngroups where " + REF + " is better (CI below 0) / tied / worse:")
for rule, ts in win.items():
    P(f"  {rule:13s} better {sum(t[2] < 0 for t in ts)}  tied {sum(t[1] <= 0 <= t[2] for t in ts)}  worse {sum(t[1] > 0 for t in ts)}")
P("\n== secondary endpoints, k = 3, group means (EDV % / ESV % / slice-area error mL) and " + REF + " - rule on slice-area error")
for rule in ["none"] + [r_ for r_ in ("conf_ne", "R_logit", "S_max", "ue", "ep", "ep_omit", "ep_area", "oracle") if r_ in rules]:
    pre = "none_" if rule == "none" else f"{rule}_k3_"
    P(f"{rule:10s} " + " | ".join(f"{g}: {x[pre + 'EDV'].mean():5.1f} {x[pre + 'ESV'].mean():5.1f} {x[pre + 'AREA'].mean():5.2f}" for g, x in D.groupby("group")))
for b in [r_ for r_ in ("conf_ne", "R_logit", "S_max", "ue") if r_ in rules]:
    for ep_ in ("AREA", "EDV", "ESV"):
        P(f"  {REF} - {b} [{ep_}]: " + " | ".join(f"{g} {f(cboot(x, f'{REF}_k3_{ep_}', f'{b}_k3_{ep_}', rng))}" for g, x in D.groupby("group")))
P("\n== oracle gap closed, EF k = 3: (none - rule) / (none - greedy oracle), per group")
for rule in rules:
    if rule == "oracle": continue
    P(f"{rule:13s} " + " ".join(f"{g} {((x.none_EF - x[f'{rule}_k3_EF']).mean() / (x.none_EF - x['oracle_k3_EF']).mean()) * 100:5.1f}%" for g, x in D.groupby("group")))
if not LV and "S_max" in rules:
    P("\n== E59d Holm over the 15 E53 comparisons (ep_omit - conf_ne / R_logit / S_max, 5 groups), seed 53")
    rng53 = np.random.default_rng(53); res = []
    for g, x in D.groupby("group"):
        for b in ("conf_ne", "R_logit", "S_max"): res.append((g, b) + cboot(x, "ep_omit_k3_EF", f"{b}_k3_EF", rng53))
    res.sort(key=lambda t: t[5]); m_ = len(res); adj, run = [], 0
    for i, t in enumerate(res): run = max(run, min(1, (m_ - i) * t[5])); adj.append(run)
    for t, a in zip(res, adj): P(f"  {t[0]} vs {t[1]:8s} {t[2]:+.2f}  raw p {t[5]:.4f}  Holm p {a:.4f}  {'significant' if a < 0.05 else 'NOT significant'}")
