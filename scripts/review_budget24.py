"""E45 (component ablation) + E46 (Ruckli-inspired baseline at slice level). Criteria in docs/PREREGISTRATION_LOG.md 'E45', 'E46'.
usage: OMP_NUM_THREADS=1 PYTHONPATH=. python scripts/review_budget24.py fit | test | mxT | m1 | mxF1 | m2A | m2B | mxA | mxB | summary
  fit     -> fits the Ruckli-style logistic risk model on the ACDC development pool (A1, A2 five-fold OOF), saves e46_ruckli_logit.json (frozen)
  <mode>  -> review_budget24{TAG}_{mode}.txt, review_budget24{TAG}_{mode}_cells.csv, review_budget24{TAG}_{mode}_perpatient.csv
  summary -> review_budget24_summary.txt over the 22 cells"""
import os, sys, json, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd, SimpleITK as sitk
from scipy import ndimage as ndi

ND = "@NNUNET_DATA@/"
SA = "@OUT_DIR@/qc/"
RHO = SA + "review_budget7_rho.json"
R = ND + "results/nnUNet/"; T = "nnUNetTrainerV2_MLflow_250epochs__nnUNetPlansv2.1"
KB = [1, 2, 3, 5, 8]
MODE = sys.argv[1]
DIL = int(os.environ.get("RB24_DIL", "3"))  # region = predicted RV dilated in-plane by DIL pixels (E46 registered 3; E48 tuning)
TAG = os.environ.get("RB24_TAG", "")  # output suffix for E48 tuned runs; empty = E46 files
CLS = int(os.environ.get("RB24_CLS", "1"))  # target class: 1 = RV (all registered runs), 3 = LV (E60)
LOGIT = SA + f"e46_ruckli_logit{TAG}.json"
RULES = ["none", "conf_ne", "ue", "ueo", "ep", "ep_omit", "R_unc", "R_mult", "R_logit", "R_logit_raw"]
CMP45 = [("ep", "ue"), ("ep_omit", "ep"), ("ueo", "ue"), ("ep_omit", "ueo"), ("ep_omit", "conf_ne")]
CMP46 = [("ep_omit", "R_logit"), ("ep", "R_logit"), ("R_mult", "R_unc"), ("R_logit", "R_unc"), ("ep_omit", "R_unc"), ("ep_omit", "R_mult"), ("ep_omit", "R_logit_raw")]
ALL_MODES = ["test", "mxT", "m1", "mxF1", "m2A", "mxA", "m2B", "mxB"]


def cfg():
    SM = {"A1": "def2d_s1", "A2": "3d_s1", "S1": "S1", "S2": "S2", "S3": "S3"}
    acdc_ts = ND + "raw/nnUNet_raw_data/Task027_ACDC/labelsTs"
    m1 = dict(gt="@MNMS1_DIR@/nnunet/labelsTs", keep_gt=True, manifest="@MNMS1_DIR@/nnunet/manifest.csv")
    if MODE == "fit":
        return dict(models={"A1": [f"{R}2d/Task027_ACDC/{T}/fold_{f}/validation_raw/" for f in range(5)], "A2": [f"{R}3d_fullres/Task027_ACDC/{T}/fold_{f}/validation_raw/" for f in range(5)]},
                    gt=ND + "raw/nnUNet_raw_data/Task027_ACDC/labelsTr", keep_gt=False, manifest=None)
    if MODE == "test":
        return dict(models={"A1": [ND + "pred_f0test/def2d_s1_npz/"], "A2": [ND + "pred_f0test/3d_s1_npz/"], "S1": [ND + "pred_f0test/sd075mm_npz/"]}, gt=acdc_ts, keep_gt=False, manifest=None)
    if MODE == "mxT":
        return dict(models={"MX": [ND + "pred_mnx/test_npz/"]}, gt=acdc_ts, keep_gt=False, manifest=None)
    if MODE == "m1":
        return dict(models={m: [f"{ND}pred_mnms/{t}_npz/"] for m, t in SM.items()}, **m1)
    if MODE == "mxF1":
        return dict(models={"MX": [f"{ND}pred_mnx/m1_full_npz/"]}, **m1)
    if MODE in ("e52m1", "e52m2"):  # E52: nnU-Net trained on the target dataset (N2 = 2D, N3 = 3D), held-out test patients
        t = MODE[-2:]
        base = m1 if t == "m1" else dict(gt="@MNMS2_DIR@/nnunet/labelsTs", keep_gt=True, manifest="@MNMS2_DIR@/nnunet/manifest.csv")
        # E69 (2026-11-28): official challenge split by default; TT_SPLIT=random gives the archived E52 random-split predictions
        PD = "pred_E52" if os.environ.get("TT_SPLIT") == "random" else "pred_E69"
        return dict(models={"N2": [f"{ND}{PD}/{t}_2d_npz/"], "N3": [f"{ND}{PD}/{t}_3d_fullres_npz/"]}, **base)
    if MODE in ("e61m1", "e61m2"):  # E61: two repeat 2D runs on the target dataset (same split / settings as E52 N2)
        t = MODE[-2:]
        base = m1 if t == "m1" else dict(gt="@MNMS2_DIR@/nnunet/labelsTs", keep_gt=True, manifest="@MNMS2_DIR@/nnunet/manifest.csv")
        PD = "pred_E61" if os.environ.get("TT_SPLIT") == "random" else "pred_E69"
        return dict(models={f"N2{r}": [f"{ND}{PD}/{t}_2d_{r}_npz/"] for r in ("rep2", "rep3")}, **base)
    v = MODE[-1]; d = "nnunet" if v == "A" else "nnunet_B"
    m2 = dict(gt=f"@MNMS2_DIR@/{d}/labelsTs", keep_gt=True, manifest=f"@MNMS2_DIR@/{d}/manifest.csv")
    if MODE in ("m2A", "m2B"):
        return dict(models={m: [f"{ND}pred_mnms2/{v}_{t}_npz/"] for m, t in SM.items()}, **m2)
    return dict(models={"MX": [f"{ND}pred_mnx/m2{v}_full_npz/"]}, **m2)


def fail_px(rvz, grz):
    """Sander-style relevant-failure pixels of one slice (as in Ruckli): drop errors within 1 px of the predicted boundary, erode once, keep error components containing a seed."""
    e = rvz ^ grz
    if not e.any(): return 0
    if not rvz.any(): return int(e.sum())
    d = np.where(rvz, ndi.distance_transform_edt(rvz), ndi.distance_transform_edt(~rvz))
    seeds = ndi.binary_erosion(e & (d > 1.0))
    if not seeds.any(): return 0
    lab, _ = ndi.label(e, structure=np.ones((3, 3)))
    ids = np.unique(lab[seeds]); ids = ids[ids > 0]
    return int(np.isin(lab, ids).sum())


def vol(args):
    case, sdir, gt, keep_gt = args
    img = sitk.ReadImage(f"{gt}/{case}.nii.gz")
    sx, sy, sz = img.GetSpacing(); g = sitk.GetArrayFromImage(img); a = sx * sy
    sm = np.load(sdir + case + ".npz")["softmax"].astype(np.float32)
    if sm.shape[1:] != g.shape:      # nnU-Net v1 stores the npz softmax inside the non-zero crop: paste it back (background = 1 outside the crop)
        bb = pickle.load(open(sdir + case + ".pkl", "rb"))["crop_bbox"]
        full = np.zeros((sm.shape[0],) + g.shape, np.float32); full[0] = 1.0
        full[(slice(None),) + tuple(slice(lo, hi) for lo, hi in bb)] = sm; sm = full
    C = sm.shape[0]
    pred = sm.argmax(0); Z = len(pred)
    rv = pred == CLS; gr = g == CLS
    pa = rv.reshape(Z, -1).sum(1) * a
    lvm = ((pred == 2) | (pred == 3)).reshape(Z, -1).any(1)
    p = sm[CLS]
    ue = np.minimum(p, 1 - p).reshape(Z, -1).sum(1) * a
    conf = np.array([1.0 - float(sm[:, z].max(0)[rv[z]].mean()) if rv[z].any() else 1.0 for z in range(Z)])
    ga = gr.reshape(Z, -1).sum(1) * a
    H = -(sm * np.log(np.clip(sm, 1e-8, 1.0))).sum(0) / np.log(C)
    UR = np.full(Z, np.nan); ra = np.zeros(Z); nf = np.zeros(Z, int)
    for z in range(Z):
        if rv[z].any():
            reg = ndi.binary_dilation(rv[z], iterations=DIL)
            UR[z] = float(H[z][reg].mean()); ra[z] = reg.sum() * a
        nf[z] = fail_px(rv[z], gr[z])
    keep = (g > 0).any((1, 2)) if keep_gt else np.ones(Z, bool)
    nb = np.zeros(Z); nn = np.zeros(Z, int)
    for z in range(Z):
        v = [pa[k] for k in (z - 1, z + 1) if 0 <= k < Z and pa[k] > 0]
        nn[z] = len(v); nb[z] = np.mean(v) if v else 0.0
    cand = (pa == 0) & lvm & (nn >= 1)
    return dict(case=case, sz=sz, keep=keep, pa=pa, ga=ga, ue=ue, conf=conf, nn=nn, nb=nb, cand=cand, UR=UR, ra=ra, nf=nf)


def ef(ed, es): return 100 * (ed - es) / max(ed, 1e-6)


def patient(VP, rho):
    """Per-patient slice table for both phases (kept slices only), with all scores except R_logit. None if ED volume < 1 ml."""
    Pd = {}
    for ph in ("ED", "ES"):
        v = VP[ph]; k = v["keep"]
        o = np.where(v["cand"], np.array([rho.get(int(n), 0.0) for n in v["nn"]]) * v["nb"], 0.0)
        Pd[ph] = dict(sz=v["sz"], pa=v["pa"][k], ga=v["ga"][k], conf=v["conf"][k], ue=v["ue"][k], ueo=np.maximum(v["ue"], o)[k], UR=v["UR"][k], ra=v["ra"][k], nf=v["nf"][k])
    V0 = {ph: Pd[ph]["pa"].sum() * Pd[ph]["sz"] / 1000.0 for ph in Pd}
    if V0["ED"] < 1.0: return None
    w = {"ED": 100 * V0["ES"] / V0["ED"] ** 2, "ES": 100 / V0["ED"]}
    ef0 = ef(V0["ED"], V0["ES"])
    items = [(ph, z) for ph in ("ED", "ES") for z in range(len(Pd[ph]["pa"]))]
    col = lambda key: np.array([Pd[ph][key][z] for ph, z in items])
    sz = np.array([Pd[ph]["sz"] for ph, z in items]) / 1000.0
    pa, ra, UR = col("pa"), col("ra"), col("UR"); emp = pa == 0
    wph = np.array([w[ph] for ph, z in items]); isES = np.array([ph == "ES" for ph, z in items])
    # perturbation sensitivities (Ruckli): exclude (slice area -> 0) and include (slice area -> region area), relative change
    S = {"EF": np.zeros(len(items)), "ESV": np.zeros(len(items)), "EDV": np.zeros(len(items))}
    for i, (ph, z) in enumerate(items):
        if emp[i]: continue
        dv_exc, dv_inc = -pa[i] * sz[i], (ra[i] - pa[i]) * sz[i]
        e = []
        for dv in (dv_exc, dv_inc):
            Vm = dict(V0); Vm[ph] = V0[ph] + dv; e.append(abs(ef(Vm["ED"], Vm["ES"]) - ef0))
        S["EF"][i] = max(e) / max(abs(ef0), 1.0)
        S["ESV" if ph == "ES" else "EDV"][i] = max(abs(dv_exc), abs(dv_inc)) / max(V0[ph], 1.0)
    Ur = np.where(emp, 0.0, np.nan_to_num(UR))
    sc = {"conf_ne": np.where(emp, -1.0, col("conf")), "ue": col("ue") * sz, "ueo": col("ueo") * sz, "ep": wph * col("ue") * sz, "ep_omit": wph * col("ueo") * sz,
          "R_unc": np.where(emp, -1.0, Ur), "R_mult": np.where(emp, -1.0, Ur * (S["EF"] + S["ESV"] + S["EDV"]) / 3.0)}
    return dict(Pd=Pd, items=items, sc=sc, S=S, Ur=Ur, emp=emp, isES=isES, nf=col("nf"))


def risk(T, th, mu=None, sd=None):
    F = np.column_stack([T["Ur"], T["S"]["EF"], T["S"]["ESV"], T["S"]["EDV"]])
    if mu is not None: F = (F - np.array(mu)) / np.array(sd)
    z = th[0] + F @ np.array(th[1:])
    return np.where(T["emp"], -1.0, 1.0 / (1.0 + np.exp(-z)))


def ef_err(Pd, fixed):
    v, g = {}, {}
    for ph, d in Pd.items():
        arr = d["pa"].copy()
        for (p2, z) in fixed:
            if p2 == ph: arr[z] = d["ga"][z]
        v[ph] = arr.sum() * d["sz"] / 1000.0; g[ph] = d["ga"].sum() * d["sz"] / 1000.0
    return abs(ef(v["ED"], v["ES"]) - ef(g["ED"], g["ES"]))


def verr(arr, ga, sz):
    vp, vg = arr.sum() * sz / 1000.0, ga.sum() * sz / 1000.0
    return abs(vp - vg) / max(vg, 1e-6) * 100


def boot(d, rng, n=2000):
    b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def load_all(c):
    if MODE == "fit":
        cs = pd.read_csv("@OUT_DIR@/nnunet_2d_oof/cases.csv").drop_duplicates("case").set_index("case")
        pmap = {k: (r["patient"], r["phase"]) for k, r in cs.iterrows()}
    elif MODE in ("test", "mxT"):
        cs = pd.read_csv("@OUT_DIR@/ftest_def2d_s1_npz_test/cases.csv").drop_duplicates("case").set_index("case")
        pmap = {k: (r["patient"], r["phase"]) for k, r in cs.iterrows()}
    else:
        mf = pd.read_csv(c["manifest"]); pmap = {r.case: (r.code, r.phase) for r in mf.itertuples()}
    V = {}
    for m, dirs in c["models"].items():
        jobs = [(f[:-4], d, c["gt"], c["keep_gt"]) for d in dirs for f in sorted(os.listdir(d)) if f.endswith(".npz")]
        with Pool(16) as p: vs = p.map(vol, jobs)
        V[m] = {}
        for v in vs:
            pt, ph = pmap[v["case"]]; V[m].setdefault(pt, {})[ph] = v
    pats = sorted(p for p in V[next(iter(V))] if set(V[next(iter(V))][p]) == {"ED", "ES"})
    return V, pats


def do_fit(V, pats, rho, P):
    from scipy.optimize import minimize
    from sklearn.metrics import roc_auc_score
    rows = []
    for m in V:
        for pt in pats:
            Tt = patient(V[m][pt], rho)
            if Tt is None: continue
            for ph in ("ED", "ES"):
                sel = np.array([p2 == ph for p2, z in Tt["items"]])
                nfi = Tt["nf"][sel].sum()
                for i in np.where(sel & ~Tt["emp"])[0]:
                    rows.append(dict(m=m, pt=pt, ph=ph, img_nf=nfi, y=float(Tt["nf"][i] > 0), U=Tt["Ur"][i], SEF=Tt["S"]["EF"][i], SESV=Tt["S"]["ESV"][i], SEDV=Tt["S"]["EDV"][i]))
    D = pd.DataFrame(rows)
    D["w"] = 0.1 + 0.9 * D.img_nf / max(D.img_nf.max(), 1)
    X = D[["U", "SEF", "SESV", "SEDV"]].values; y = D.y.values; wt = D.w.values
    def fitw(Xf, yf, wf):
        def loss(th):
            z = th[0] + Xf @ th[1:]; pr = np.clip(1 / (1 + np.exp(-z)), 1e-7, 1 - 1e-7)
            return -(wf * (yf * np.log(pr) + (1 - yf) * np.log(1 - pr))).sum() / wf.sum()
        r = minimize(loss, np.zeros(5), method="L-BFGS-B", bounds=[(-10, 10), (-10, 10), (0, None), (0, None), (0, None)])
        return r.x
    up = sorted(D.pt.unique()); fold = {p: i % 5 for i, p in enumerate(up)}; fid = D.pt.map(fold).values
    mu, sd = X.mean(0), X.std(0)
    P(f"fit pool: {len(D)} non-empty slices, {len(up)} patients, models {sorted(D.m.unique())}; slice failure rate {y.mean():.3f}; feature mean {np.round(mu, 4).tolist()} sd {np.round(sd, 4).tolist()}")
    out = {}
    for name, Xs in (("raw", X), ("std", (X - mu) / sd)):
        oof = np.zeros(len(y))
        for f in range(5):
            th = fitw(Xs[fid != f], y[fid != f], wt[fid != f]); oof[fid == f] = th[0] + Xs[fid == f] @ th[1:]
        th = fitw(Xs, y, wt); out[name] = th.tolist()
        P(f"[{name}] cross-fitted AUROC for slice failure: R_logit {roc_auc_score(y, oof):.3f}; U_R alone {roc_auc_score(y, X[:, 0]):.3f}; S_EF alone {roc_auc_score(y, X[:, 1]):.3f}")
        P(f"[{name}] frozen coefficients (b, a_U, c_EF, c_ESV, c_EDV): {np.round(th, 4).tolist()}")
    json.dump(dict(theta=out["std"], theta_raw=out["raw"], mu=mu.tolist(), sd=sd.tolist(), dil=DIL, n_slices=len(D)), open(LOGIT, "w"))


def evaluate(V, pats, rho, th, P):
    rng45, rng46 = np.random.default_rng(45), np.random.default_rng(46)
    cells, pp = [], []
    for m in V:
        res = {t: {r: [] for r in RULES} for t in ("EF", "ESV", "EDV")}
        for pt in pats:
            Tt = patient(V[m][pt], rho)
            if Tt is None: continue
            Pd, items = Tt["Pd"], Tt["items"]; sc = dict(Tt["sc"]); sc["R_logit"] = risk(Tt, th["theta"], th["mu"], th["sd"]); sc["R_logit_raw"] = risk(Tt, th["theta_raw"])
            e0 = ef_err(Pd, set()); res["EF"]["none"].append([e0] * len(KB)); row = dict(model=m, patient=pt, none=e0)
            for r in RULES[1:]:
                order = np.argsort(-sc[r], kind="stable")
                vals = [ef_err(Pd, {items[i] for i in order[:k]}) for k in KB]; res["EF"][r].append(vals)
                for k, x in zip(KB, vals): row[f"{r}_k{k}"] = x
            pp.append(row)
            for tgt, ph in (("ESV", "ES"), ("EDV", "ED")):
                d = Pd[ph]; idx = np.array([i for i, (p2, z) in enumerate(items) if p2 == ph]); zs = np.array([items[i][1] for i in idx])
                e0v = verr(d["pa"], d["ga"], d["sz"]); res[tgt]["none"].append([e0v] * len(KB))
                for r in RULES[1:]:
                    order = zs[np.argsort(-sc[r][idx], kind="stable")]
                    out = []
                    for k in KB:
                        arr = d["pa"].copy(); s = order[:k]; arr[s] = d["ga"][s]; out.append(verr(arr, d["ga"], d["sz"]))
                    res[tgt][r].append(out)
        row = dict(cell=f"{MODE}:{m}")
        P(f"\n== {m}")
        for tgt in ("EF", "ESV", "EDV"):
            Rr = {r: np.array(v) for r, v in res[tgt].items()}; row["n"] = len(Rr["ep_omit"])
            P(f"  [{tgt}] n={row['n']} mean error at k={KB}")
            for r in RULES:
                P(f"    {r:8s} " + " ".join(f"{x:6.2f}" for x in Rr[r].mean(0)))
                for i, k in enumerate(KB): row[f"{tgt}_{r}_k{k}"] = float(Rr[r][:, i].mean())
            for tag, cmps, rng in (("E45", CMP45, rng45), ("E46", CMP46, rng46)):
                for a_, b_ in cmps:
                    s_ = []
                    for i, k in enumerate(KB):
                        pt_, lo, hi = boot(Rr[a_][:, i] - Rr[b_][:, i], rng)
                        row[f"{tgt}_{a_}-{b_}_k{k}"] = pt_; row[f"{tgt}_{a_}-{b_}_k{k}_lo"] = lo; row[f"{tgt}_{a_}-{b_}_k{k}_hi"] = hi
                        s_.append(f"k={k} {pt_:+.2f} [{lo:+.2f},{hi:+.2f}]")
                    P(f"    {tag} {a_}-{b_}: " + "  ".join(s_))
        cells.append(row)
    pd.DataFrame(cells).to_csv(f"{SA}review_budget24{TAG}_{MODE}_cells.csv", index=False)
    pd.DataFrame(pp).to_csv(f"{SA}review_budget24{TAG}_{MODE}_perpatient.csv", index=False)


def summary(P):
    D = pd.concat([pd.read_csv(f"{SA}review_budget24{TAG}_{m}_cells.csv") for m in ALL_MODES], ignore_index=True)
    P(f"cells: {len(D)}")
    v = lambda n: "supported" if n >= 19 else ("partly" if n >= 14 else "not supported")
    def cnt(col): return int((D[col + "_hi"] < 0).sum()), int((D[col + "_lo"] > 0).sum())
    for tgt in ("EF", "ESV", "EDV"):
        P(f"\n== RV {tgt}: mean error over cells")
        P("  rule      " + " ".join(f"k={k:<5d}" for k in KB))
        for r in RULES: P(f"  {r:9s} " + " ".join(f"{D[f'{tgt}_{r}_k{k}'].mean():7.2f}" for k in KB))
        for tag, cmps in (("E45", CMP45), ("E46", CMP46)):
            for a_, b_ in cmps:
                s_ = []
                for k in KB:
                    b, w = cnt(f"{tgt}_{a_}-{b_}_k{k}"); s_.append(f"k={k}: {D[f'{tgt}_{a_}-{b_}_k{k}'].mean():+.2f} ({b} better/{w} worse)")
                P(f"  {tag} {a_} - {b_}: " + " | ".join(s_))
    P("\n== registered verdicts (RV EF, k = 3, cells with CI excluding 0)")
    for name, col in (("E45 A1 sensitivity: ep - ue", "EF_ep-ue_k3"), ("E45 A2 omission: ep_omit - ep", "EF_ep_omit-ep_k3"),
                      ("E46 R1: ep_omit - R_logit", "EF_ep_omit-R_logit_k3"), ("E46 R2: ep - R_logit", "EF_ep-R_logit_k3")):
        b, w = cnt(col); P(f"  {name}: better in {b}/{len(D)}, worse in {w} -> {v(b)}")
    P("\n== per cell, RV EF k = 3 (mean error)")
    P("  cell        n   none conf_ne    ue    ueo    ep  ep_omit R_unc R_mult R_logit")
    for _, r in D.iterrows():
        P(f"  {r['cell']:10s} {int(r['n']):4d} " + " ".join(f"{r[f'EF_{x}_k3']:6.2f}" for x in RULES))


if __name__ == "__main__":
    out = open(f"{SA}review_budget24{TAG}_{MODE}.txt", "w")
    def P(*a): print(*a, flush=True); print(*a, file=out, flush=True)
    if MODE == "summary": summary(P); sys.exit(0)
    rho = {int(k): v for k, v in json.load(open(RHO)).items()}
    c = cfg(); V, pats = load_all(c)
    P(f"E45/E46 {MODE}: {len(pats)} subjects; frozen constants {rho}")
    if MODE == "fit": do_fit(V, pats, rho, P); sys.exit(0)
    th = json.load(open(LOGIT))
    P(f"frozen Ruckli-style logistic coefficients: standardised {np.round(th['theta'], 4).tolist()}; raw {np.round(th['theta_raw'], 4).tolist()}")
    evaluate(V, pats, rho, th, P)
