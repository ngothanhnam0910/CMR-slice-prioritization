"""E82 (docs/PREREGISTRATION_LOG.md 'E82'): calibration of the RV softmax channel and agreement of u_s with the true misclassified area.
usage: OMP_NUM_THREADS=1 python scripts/e82.py -> qc/e82.txt"""
import os, sys, json, pickle
import numpy as np, pandas as pd, SimpleITK as sitk
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = [sys.argv[0], "test"]
import review_budget24 as rb
SA = rb.SA
G = {"test": "G1 ACDC-trained nnU-Net/S1", "mxT": "G1 MedNeXt", "m1": "G2", "mxF1": "G2 MedNeXt", "m2A": "G3 variant A", "mxA": "G3 MedNeXt A", "m2B": "G3 variant B", "mxB": "G3 MedNeXt B", "e52m1": "G4", "e52m2": "G5"}
NB = 10; _vol = rb.vol

def vol2(args):
    d = _vol(args)
    case, sdir, gt, keep_gt = args
    img = sitk.ReadImage(f"{gt}/{case}.nii.gz"); sx, sy, sz = img.GetSpacing(); g = sitk.GetArrayFromImage(img); a = sx * sy
    sm = np.load(sdir + case + ".npz")["softmax"].astype(np.float32)
    if sm.shape[1:] != g.shape:
        bb = pickle.load(open(sdir + case + ".pkl", "rb"))["crop_bbox"]
        full = np.zeros((sm.shape[0],) + g.shape, np.float32); full[0] = 1.0
        full[(slice(None),) + tuple(slice(lo, hi) for lo, hi in bb)] = sm; sm = full
    Z = len(g); p = sm[rb.CLS]; pred = sm.argmax(0) == rb.CLS; gr = g == rb.CLS; k = d["keep"]
    pk, gk = p[k], gr[k]
    b = np.minimum((pk * NB).astype(int), NB - 1)
    n = np.bincount(b.ravel(), minlength=NB); pos = np.bincount(b.ravel(), weights=gk.ravel().astype(float), minlength=NB); sp = np.bincount(b.ravel(), weights=pk.ravel().astype(float), minlength=NB)
    mid = (pk > 0.02) & (pk < 0.98); n2 = int(mid.sum())
    d["h"] = (n, pos, sp, n2, float((pk[mid]).sum()), float(gk[mid].sum()))
    d["xor"] = (pred ^ gr).reshape(Z, -1).sum(1) * a
    return d
rb.vol = vol2
rows, H = [], {}
for mode, g in G.items():
    rb.MODE = mode; V, pats = rb.load_all(rb.cfg())
    n = np.zeros(NB); pos = np.zeros(NB); sp = np.zeros(NB); n2 = s2 = g2 = 0.0
    for m in V:
        for pt in pats:
            VP = V[m][pt]
            for ph in ("ED", "ES"):
                v = VP[ph]; k = v["keep"]; h = v["h"]
                n += h[0]; pos += h[1]; sp += h[2]; n2 += h[3]; s2 += h[4]; g2 += h[5]
                for z in np.where(k)[0]:
                    if v["pa"][z] > 0 or v["ga"][z] > 0:
                        rows.append(dict(mode=mode, grp=g, ue=v["ue"][z], xor=v["xor"][z], net=abs(v["pa"][z] - v["ga"][z])))
    N = n.sum(); ece = sum(n[b] / N * abs(sp[b] / n[b] - pos[b] / n[b]) for b in range(NB) if n[b] > 0)
    ece_mid = abs(s2 - g2) / max(n2, 1)  # one-bin ECE over uncertain pixels (0.02 < p < 0.98): mean p minus fraction GT-RV
    H[mode] = (g, N, ece, n2, s2 / max(n2, 1), g2 / max(n2, 1))
    print(mode, "done", flush=True)
D = pd.DataFrame(rows); D.to_csv(SA + "e82_slices.csv", index=False)
out = open(SA + "e82.txt", "w")
def P(*a): print(*a); print(*a, file=out, flush=True)
P("E82: RV softmax calibration (pixel level, 10 bins) and agreement of u_s with the true misclassified area (slices with predicted or reference RV > 0)")
P(f"{'mode':8s} {'group':28s} {'pixels':>12s} {'ECE':>7s} {'uncertain px':>13s} {'mean p':>7s} {'frac GT':>8s} | {'slices':>7s} {'sum u/sum xor':>14s} {'rho(u,xor)':>11s} {'rho(u,net)':>11s}")
for mode, (g, N, ece, n2, mp, fg) in H.items():
    x = D[D["mode"] == mode]
    P(f"{mode:8s} {g:28s} {int(N):12d} {ece:7.4f} {n2:13.0f} {mp:7.3f} {fg:8.3f} | {len(x):7d} {x.ue.sum() / x.xor.sum():14.2f} {spearmanr(x.ue, x.xor)[0]:11.2f} {spearmanr(x.ue, x.net)[0]:11.2f}")
emax = max(v[2] for k, v in H.items() if k not in ("m2B", "mxB") or True)
P(f"\nmax ECE over modes {emax:.4f}; criterion ECE <= 0.01 in every mode: {'MET' if emax <= 0.01 else 'NOT MET'}")
