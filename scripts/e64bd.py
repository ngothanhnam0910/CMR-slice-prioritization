"""E64b / E64d (docs/PREREGISTRATION_LOG.md 'E62-E64'): review-induced increases of the RV EF error at k = 3, from qc/e59_rows.csv.
(Originally computed inline on 2026-11-24/27; written as a script on 2026-11-28 for the E69 re-run; reproduces the archived e64b.txt / e64d.txt.)
usage: python scripts/e64bd.py -> qc/e64b.txt, qc/e64d.txt"""
import numpy as np, pandas as pd
SA = "@OUT_DIR@/qc/"
D = pd.read_csv(SA + "e59_rows.csv")
R = ["conf_ne", "R_logit", "S_max", "basal_first", "ep_omit", "random", "oracle"]
with open(SA + "e64b.txt", "w") as o:
    o.write("E64b: % of rows with RV EF error at k=3 > error without review + 1 point (mean increase in those rows)\n")
    o.write("group  n   " + "".join(f"{r:>18s}" for r in R) + "\n")
    for g, x in list(D.groupby("group")) + [("all", D)]:
        cells = []
        for r in R:
            d = x[f"{r}_k3_EF"] - x.none_EF; m = d > 1
            cells.append(f"{m.mean() * 100:5.1f}% ({d[m].mean() if m.any() else 0:+.2f})")
        o.write(f"{g:5s} {len(x):5d}  " + "".join(f"{c:>18s}" for c in cells) + "\n")
b = pd.cut(D.none_EF, [-1, 2, 5, 1e9], labels=["<2", "2-5", ">5"], right=False)
with open(SA + "e64d.txt", "w") as o:
    o.write(f"E64d share of rows per bin: {b.value_counts(normalize=True).round(3).to_dict()}\n")
    o.write("increase > 1 point after k=3, by error before review (rate %, n rows in bin)\n")
    for r in ["ep_omit", "conf_ne", "R_logit", "S_max", "basal_first"]:
        a = D[f"{r}_k3_EF"]; inc = a > D.none_EF + 1
        s = " | ".join(f"{k}: {inc[b == k].mean() * 100:4.1f}%" for k in ["<2", "2-5", ">5"])
        o.write(f"{r:11s} all {inc.mean() * 100:4.1f}% | {s} | increased rows ending >5: {(a[inc] > 5).mean() * 100:4.1f}% | rows pushed from <=5 to >5: {((D.none_EF <= 5) & (a > 5)).mean() * 100:4.1f}%\n")
print(open(SA + "e64b.txt").read() + open(SA + "e64d.txt").read())
