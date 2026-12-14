"""E76 step 2 (docs/PREREGISTRATION_LOG.md 'E76'): orders on the three-run ensembles, incl. disagreement scores MI and STD.
usage: OMP_NUM_THREADS=1 python scripts/e76.py   (after e76_build.py) -> qc/e76.txt, qc/e76_rows.csv"""
import os, sys, json, pickle
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = [sys.argv[0], "test"]
import review_budget24 as rb
SA = rb.SA; ND = rb.ND
G = {"m1": "G2", "m2A": "G3", "m2B": "G3", "e52m1": "G4", "e52m2": "G5"}
MODES = ["m1", "m2A", "m2B", "e52m1", "e52m2"]
rho = {int(k): v for k, v in json.load(open(rb.RHO)).items()}; th = json.load(open(rb.LOGIT))
DIS = pickle.load(open(SA + "e76_disagree.pkl", "rb"))
_cfg0 = rb.cfg


def cfg_ens():
    c = _cfg0()  # gt / keep_gt / manifest of the original mode
    c["models"] = {"ENS": [f"{ND}pred_E76/{rb.MODE}_ens_npz/"]}
    return c


rb.cfg = cfg_ens
RULES = ["conf_ne", "ue", "MI", "STD", "R_logit", "basal_first", "ep_omit"]


def basal_dist(Pd):
    a = Pd["ED"]["pa"]; Z = len(a); first = a[: Z // 2].sum() >= a[Z - Z // 2:].sum()
    return {ph: (np.arange(len(Pd[ph]["pa"])) if first else np.arange(len(Pd[ph]["pa"]))[::-1]).astype(float) for ph in Pd}


rows = []
for mode in MODES:
    rb.MODE = mode; c = rb.cfg(); V, pats = rb.load_all(c)
    for m in V:
        for pt in pats:
            T = rb.patient(V[m][pt], rho)
            if T is None: continue
            Pd, items = T["Pd"], T["items"]
            sz = np.array([Pd[ph]["sz"] for ph, z in items]) / 1000
            mi = np.concatenate([DIS[(mode, V[m][pt][ph]["case"])][0][V[m][pt][ph]["keep"]] for ph in ("ED", "ES")]) * sz
            sd = np.concatenate([DIS[(mode, V[m][pt][ph]["case"])][1][V[m][pt][ph]["keep"]] for ph in ("ED", "ES")]) * sz
            isES = np.array([ph == "ES" for ph, z in items]); bd = basal_dist(Pd); dist = np.array([bd[ph][z] for ph, z in items])
            sc = {"conf_ne": T["sc"]["conf_ne"], "ue": T["sc"]["ue"], "MI": mi, "STD": sd, "R_logit": rb.risk(T, th["theta"], th["mu"], th["sd"]),
                  "basal_first": -(dist * 2 + (~isES)), "ep_omit": T["sc"]["ep_omit"]}
            om = {it for it in items if Pd[it[0]]["ga"][it[1]] > 0 and Pd[it[0]]["pa"][it[1]] == 0}
            r = dict(group=G[mode], mode=mode, model=m, patient=str(pt), none=rb.ef_err(Pd, set()), has_omit=bool(om))
            for rule, s in sc.items():
                order = np.argsort(-s, kind="stable")
                for k in (1, 3): r[f"{rule}_k{k}"] = rb.ef_err(Pd, {items[i] for i in order[:k]})
                r[f"{rule}_hit3"] = any(items[i] in om for i in order[:3])
            rows.append(r)
    print(mode, "done", flush=True)

D = pd.DataFrame(rows); D.to_csv(SA + "e76_rows.csv", index=False); D["cl"] = D.group + ":" + D.patient
out = open(SA + "e76.txt", "w")
def P(*a): print(*a); print(*a, file=out, flush=True)
rng = np.random.default_rng(76)


def cboot(x, a, b, n=2000):
    d = (x[a] - x[b]).groupby(x.cl).agg(["sum", "count"]); s, cnt = d["sum"].values, d["count"].values
    bs = np.array([(lambda i: s[i].sum() / cnt[i].sum())(rng.integers(0, len(s), len(s))) for _ in range(n)])
    pt = s.sum() / cnt.sum(); p = min(1.0, 2 * min((bs >= 0).mean(), (bs <= 0).mean()) + 1 / n)
    return pt, np.percentile(bs, 2.5), np.percentile(bs, 97.5), p


P(f"E76: ensemble rows {len(D)}; groups " + ", ".join(f"{g} {n}" for g, n in D.group.value_counts().sort_index().items()))
for k in (1, 3):
    P(f"\n== mean RV EF error on the ensemble, k = {k}")
    P("rule          " + " ".join(f"{g:>6s}" for g in sorted(D.group.unique())) + "   mean")
    for rule in ["none"] + RULES:
        cn = "none" if rule == "none" else f"{rule}_k{k}"
        gm = D.groupby("group")[cn].mean(); P(f"{rule:13s} " + " ".join(f"{v:6.2f}" for v in gm.values) + f" {gm.mean():6.2f}")

# single-member reference (same groups): ep_omit and none, mean of the members' rows
E = pd.read_csv(SA + "e59_rows.csv"); E61 = pd.read_csv(SA + "e61_rows.csv")
mem = pd.concat([E[E["mode"].isin(["m1", "m2A", "m2B"]) & E.model.isin(["S1", "S2", "S3"])],
                 E[E["mode"].isin(["e52m1", "e52m2"]) & (E.model == "N2")],
                 E61.assign(group=E61["mode"].map({"e61m1": "G4", "e61m2": "G5"}))])
P("\n== single members (mean over the three runs' rows) vs ensemble, k = 3")
for g in sorted(D.group.unique()):
    x = mem[mem.group == g]
    P(f"  {g}: members none {x.none_EF.mean():.2f}, conf_ne {x.conf_ne_k3_EF.mean():.2f}, ep_omit {x.ep_omit_k3_EF.mean():.2f} | ensemble none {D[D.group == g].none.mean():.2f}, conf_ne {D[D.group == g].conf_ne_k3.mean():.2f}, ep_omit {D[D.group == g].ep_omit_k3.mean():.2f}")

P("\n== omitted RV slice under the ensemble prediction: rows, and share whose 3 picks include one")
O = D[D.has_omit]
P(f"  rows with an omitted slice: {len(O)} of {len(D)} (" + ", ".join(f"{g} {v*100:.0f}%" for g, v in D.groupby('group').has_omit.mean().items()) + ")")
P("  rule          " + " ".join(f"{g:>6s}" for g in sorted(O.group.unique())) + "    all")
for rule in RULES:
    gm = O.groupby("group")[f"{rule}_hit3"].mean() * 100
    P(f"  {rule:13s} " + " ".join(f"{v:5.0f}%" for v in gm.values) + f" {O[f'{rule}_hit3'].mean()*100:5.1f}%")

P("\n== primary: ep_omit - rule, k = 3, cluster bootstrap (2000, seed 76), Holm over 20")
res = []
for b in ["conf_ne", "ue", "MI", "STD", "R_logit"]:
    for g, x in D.groupby("group"): res.append((b, g) + cboot(x, "ep_omit_k3", f"{b}_k3"))
ps = np.array([r[-1] for r in res]); order = np.argsort(ps); adj = np.empty(len(ps)); run = 0
for rank, i in enumerate(order): run = max(run, min(1.0, ps[i] * (len(ps) - rank))); adj[i] = run
for (b, g, pt, lo, hi, p), pa in zip(res, adj):
    P(f"  {b:8s} {g}: {pt:+.2f} [{lo:+.2f},{hi:+.2f}]  p {p:.4f}  Holm {pa:.4f}")
for b in ["MI", "STD"]:
    nb = sum(1 for r in res if r[0] == b and r[4] < 0)
    P(f"  ep_omit better than {b} (CI below 0) in {nb}/4 groups")
P("\n== secondary: ep_omit - rule, k = 1")
for b in ["conf_ne", "ue", "MI", "STD", "R_logit", "basal_first"]:
    P(f"  {b:11s}: " + " | ".join(f"{g} " + "{:+.2f} [{:+.2f},{:+.2f}]".format(*cboot(x, 'ep_omit_k1', f'{b}_k1')[:3]) for g, x in D.groupby("group")))
P("  basal_first k = 3: " + " | ".join(f"{g} " + "{:+.2f} [{:+.2f},{:+.2f}]".format(*cboot(x, 'ep_omit_k3', 'basal_first_k3')[:3]) for g, x in D.groupby("group")))
