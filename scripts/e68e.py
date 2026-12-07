"""E68e (docs/PREREGISTRATION_LOG.md 'E68'): omission constants, development pool diagnostic. usage: OMP_NUM_THREADS=1 python scripts/e68e.py dev"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from multiprocessing import Pool
import review_budget7 as r7
c = r7.cfg(); rows = []
for m, dirs in c["models"].items():
    jobs = [(f[:-4], d, c["gt"], c["keep_gt"]) for d in dirs for f in sorted(os.listdir(d)) if f.endswith(".npz")]
    with Pool(12) as p: vs = p.map(r7.vol, jobs)
    for v in vs:
        for z in np.where(v["cand"] & v["keep"])[0]:
            Z = len(v["pa"]); rows.append(dict(model=m, case=v["case"], n=int(v["nn"][z]), ga=v["ga"][z], nb=v["nb"][z], pos=z / max(Z - 1, 1)))
D = pd.DataFrame(rows); out = open(r7.SA + "e68e.txt", "w")
for n, x in D.groupby("n"):
    s = f"n={n}: candidates {len(x)}, with reference RV > 0 {(x.ga > 0).mean() * 100:.0f}%, mean neighbour area {x.nb.mean():.0f} mm2, mean ref area if > 0 {x.ga[x.ga > 0].mean():.0f} mm2, ratio of sums {x.ga.sum() / x.nb.sum():.3f}, rel. position median {x.pos.median():.2f}"
    print(s); print(s, file=out)
