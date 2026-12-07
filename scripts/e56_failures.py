"""E56 failure cases (docs/PREREGISTRATION_LOG.md 'E53-E56'): rows with ep_omit RV EF error > 5 at k = 3 -> qc/e56_failures.csv, qc/e56_failures.txt
Also exports, for every row, whether the rule has >= 1 omission candidate (deployable omission flag, E54 descriptive)."""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = [sys.argv[0], "test"]
import review_budget24 as rb
SA = rb.SA
G = {"test": "G1", "mxT": "G1", "m1": "G2", "mxF1": "G2", "m2A": "G3", "mxA": "G3", "m2B": "G3", "mxB": "G3", "e52m1": "G4", "e52m2": "G5"}
rho = {int(k): v for k, v in json.load(open(rb.RHO)).items()}
rows = []
for mode, grp in G.items():
    rb.MODE = mode; V, pats = rb.load_all(rb.cfg())
    for m in V:
        for pt in pats:
            T = rb.patient(V[m][pt], rho)
            if T is None: continue
            Pd, items = T["Pd"], T["items"]; sc = T["sc"]["ep_omit"]
            ue = np.concatenate([Pd[ph]["ue"] for ph in ("ED", "ES")]); ueo = np.concatenate([Pd[ph]["ueo"] for ph in ("ED", "ES")])
            pa = np.concatenate([Pd[ph]["pa"] for ph in ("ED", "ES")]); ga = np.concatenate([Pd[ph]["ga"] for ph in ("ED", "ES")])
            flagged = ueo > ue + 1e-9
            order = np.argsort(-sc, kind="stable"); rank = np.empty(len(order), int); rank[order] = np.arange(1, len(order) + 1)
            ours = {items[i] for i in order[:3]}; e_ours = rb.ef_err(Pd, ours)
            r = dict(mode=mode, group=grp, model=m, patient=pt, none=rb.ef_err(Pd, set()), ep_omit_k3=e_ours, any_flag=bool(flagged.any()))
            if e_ours > 5:
                fixed, gains = set(), []
                for _ in range(3):  # greedy oracle
                    best = min((i for i in range(len(items)) if items[i] not in fixed), key=lambda i: rb.ef_err(Pd, fixed | {items[i]}))
                    fixed.add(items[best]); gains.append(best)
                r["oracle_k3"] = rb.ef_err(Pd, fixed)
                if r["oracle_k3"] > 5: r["cls"] = "A not fixable with 3 slices"
                else:
                    i = next(j for j in gains if items[j] not in ours)
                    if pa[i] == 0 and ga[i] > 0: r["cls"] = "C empty, flagged but outranked" if flagged[i] else "B empty, not flagged"
                    else: r["cls"] = "D near miss (rank 4-6)" if rank[i] <= 6 else "E confident error (rank > 6)"
                    r["phase"], r["rank"] = items[i][0], int(rank[i])
            rows.append(r)
    print(mode, "done", flush=True)
D = pd.DataFrame(rows); D.to_csv(SA + "e56_rows.csv", index=False)
F = D[D.ep_omit_k3 > 5]; out = open(SA + "e56_failures.txt", "w")
def P(*a): print(*a); print(*a, file=out)
P("== E56 rows with ep_omit RV EF error > 5 at k = 3, class shares (%) per group")
P(pd.crosstab(F.group, F.cls, normalize="index").mul(100).round(1).to_string())
P("\nn failures / rows: " + ", ".join(f"{g} {len(F[F.group == g])}/{len(D[D.group == g])}" for g in sorted(D.group.unique())))
P("all groups: " + F.cls.value_counts(normalize=True).mul(100).round(1).to_string().replace("\n", "; "))
P("\nphase of the missed slice (classes B-E): " + F.dropna(subset=["phase"]).phase.value_counts(normalize=True).mul(100).round(1).to_string().replace("\n", "; "))
P("error without review in failures (mean): " + ", ".join(f"{g} {x.none.mean():.1f}" for g, x in F.groupby("group")))
P("\n== deployable omission flag (>= 1 rule candidate slice): share of rows per group")
P(D.groupby("group").any_flag.mean().mul(100).round(1).to_string())
