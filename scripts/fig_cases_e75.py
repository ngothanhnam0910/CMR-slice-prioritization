"""E75 (docs/PREREGISTRATION_LOG.md 'E75'): qualitative figure, 4 cases; A-C restricted to rows where ep_omit beats BOTH basal_first and R_logit by >= 0.1.
usage: OMP_NUM_THREADS=1 python scripts/fig_cases_e75.py -> @PAPER_DIR@/figures/fig_cases75_{ieee,arxiv}.{pdf,png}, qc/e75.txt"""
import os, sys, json, pickle
import numpy as np, pandas as pd, SimpleITK as sitk
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = [sys.argv[0], "test"]
import review_budget24 as rb
SA = rb.SA; FIG = "@PAPER_DIR@/figures/"
out = open(SA + "e75.txt", "w")
def P(*a): print(*a); print(*a, file=out, flush=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"], "mathtext.fontset": "stix"})
rho = {int(k): v for k, v in json.load(open(rb.RHO)).items()}; th = json.load(open(rb.LOGIT))
RULES = [("basal_first", "Basal-first", "#8a8a8a", "D"), ("R_logit", "Ruckli-style", "#1baf7a", "^"), ("ep_omit", "EF-Omit", "#2a78d6", "o")]
COL = {1: "#e8508f", 2: "#9ec5f4", 3: "#6250d6"}

key = ["mode", "model", "patient"]
E = pd.read_csv(SA + "e59_rows.csv"); E["patient"] = E.patient.astype(str)
A71 = pd.read_csv(SA + "e71_rows.csv"); A71["patient"] = A71.patient.astype(str)
A72 = pd.read_csv(SA + "e72_rows.csv"); A72["patient"] = A72.patient.astype(str)
X = E.merge(A71[key + ["ue_k3", "ep_k3"]], on=key).merge(A72[key + ["dom_dist", "omit"]], on=key)
X = X[X["mode"].isin(["e52m1", "e52m2"]) & (X.model == "N2")].copy()
P(f"pool rows {len(X)}")


def basal_dist(Pd):
    a = Pd["ED"]["pa"]; Z = len(a); first = a[: Z // 2].sum() >= a[Z - Z // 2:].sum()
    return {ph: (np.arange(len(Pd[ph]["pa"])) if first else np.arange(len(Pd[ph]["pa"]))[::-1]).astype(float) for ph in Pd}


def analyse(r):
    rb.MODE = r["mode"]; c = rb.cfg(); sdir = c["models"]["N2"][0]
    mf = pd.read_csv(c["manifest"]); mf = mf[mf.code.astype(str) == r.patient].set_index("phase").case.to_dict()
    VP = {ph: rb.vol((mf[ph], sdir, c["gt"], c["keep_gt"])) for ph in ("ED", "ES")}
    T = rb.patient(VP, rho); Pd, items = T["Pd"], T["items"]
    isES = np.array([ph == "ES" for ph, z in items]); bd = basal_dist(Pd); dist = np.array([bd[ph][z] for ph, z in items])
    sc = {"ep_omit": T["sc"]["ep_omit"], "R_logit": rb.risk(T, th["theta"], th["mu"], th["sd"]), "basal_first": -(dist * 2 + (~isES)), "ue": T["sc"]["ue"]}
    pick3 = {k: [items[i] for i in np.argsort(-s, kind="stable")[:3]] for k, s in sc.items()}
    err = {k: rb.ef_err(Pd, set(v)) for k, v in pick3.items()}
    for k in ("ep_omit", "R_logit", "basal_first", "ue"): assert abs(err[k] - r[f"{k}_k3_EF"]) < 1e-6, k
    err0 = rb.ef_err(Pd, set())
    gain = {it: err0 - rb.ef_err(Pd, {it}) for it in items}  # EF-error reduction if this slice alone is corrected
    om = [(ph, z) for ph, z in items if Pd[ph]["ga"][z] > 0 and Pd[ph]["pa"][z] == 0]
    V0 = {ph: Pd[ph]["pa"].sum() * Pd[ph]["sz"] / 1000 for ph in Pd}
    w = {"ED": 100 * V0["ES"] / V0["ED"] ** 2, "ES": 100 / V0["ED"]}
    werr = {it: w[it[0]] * abs(Pd[it[0]]["pa"][it[1]] - Pd[it[0]]["ga"][it[1]]) * Pd[it[0]]["sz"] / 1000 for it in items}
    sgn = {"ED": w["ED"], "ES": -w["ES"]}  # dEF/dV per phase
    contrib = {it: sgn[it[0]] * (Pd[it[0]]["pa"][it[1]] - Pd[it[0]]["ga"][it[1]]) * Pd[it[0]]["sz"] / 1000 for it in items}  # first-order share of (predicted - reference) EF
    return dict(c=c, sdir=sdir, mf=mf, VP=VP, Pd=Pd, items=items, pick3=pick3, err=err, err0=err0, gain=gain, om=om, dist=dict(zip(items, dist)), wr=V0["ED"] / V0["ES"], contrib=contrib, dom=max(items, key=lambda it: werr[it]))


def pick_median(sub, col, used):
    med = sub[col].median(); sub = sub.assign(dist_=(sub[col] - med).abs()).sort_values(["dist_", "mode", "patient"])
    for _, r in sub.iterrows():
        if r.patient not in used: return r, med


used, sel = set(), []
# A: omitted slice picked by ep_omit
OM = X[X.patient.isin(X.patient)].copy(); cand = []
for _, r in X.iterrows():
    a = analyse(r)
    if a["om"] and any(it in a["om"] for it in a["pick3"]["ep_omit"]): cand.append(r)
SA_ = pd.DataFrame(cand)
X["d"] = np.minimum(X.basal_first_k3_EF, X.R_logit_k3_EF) - X.ep_omit_k3_EF
SA_["d"] = np.minimum(SA_.basal_first_k3_EF, SA_.R_logit_k3_EF) - SA_.ep_omit_k3_EF
imp = X.d >= 0.1; worse = (X.ep_omit_k3_EF - np.maximum(X.basal_first_k3_EF, X.R_logit_k3_EF)) >= 0.1
P(f"base rates over {len(X)} rows: ep_omit improved over both by >= 0.1: {imp.mean()*100:.1f}% ({imp.sum()}); worse than both by >= 0.1: {worse.mean()*100:.1f}% ({worse.sum()})")
rules = [("A", "Omitted RV", SA_[SA_.d >= 0.1], "d"),
         ("B", "EF weighting", X[(X.omit == "none") & (X.ep_k3 < X.ue_k3) & imp], "d"),
         ("C", "Main error away from the base", X[(X.dom_dist >= 2) & imp], "d"),
         ("D", "Failure", X[X.ep_omit_k3_EF > X.none_EF + 1].assign(d=lambda x: x.ep_omit_k3_EF - x.none_EF), "d")]
for L, name, sub, col in rules:
    r, med = pick_median(sub, col, used); used.add(r.patient); sel.append((L, name, r, len(sub)))
    P(f"{L} {name}: pool {len(sub)}, median {col} {med:.2f} -> {r['mode']} {r.patient} ({col} {r[col]:.2f}); none {r.none_EF:.2f}, basal_first {r.basal_first_k3_EF:.2f}, R_logit {r.R_logit_k3_EF:.2f}, ep_omit {r.ep_omit_k3_EF:.2f}")

LAYOUTS = {"ieee": dict(FIGSIZE=(7.16, 2.8), NR=2, NC=2, HS=0.5, TOP=0.91, BOT=0.12, F=1.0, LEGNCOL=4),
           "arxiv": dict(FIGSIZE=(6.5, 8.6), NR=4, NC=1, HS=0.42, TOP=0.955, BOT=0.075, F=1.55, LEGNCOL=2)}
for LAY, cfgL in LAYOUTS.items():
    globals().update(cfgL)
    fig = plt.figure(figsize=FIGSIZE)
    outer = fig.add_gridspec(NR, NC, wspace=0.1, hspace=HS, left=0.005, right=0.995, top=TOP, bottom=BOT)
    for j, (L, name, r, npool) in enumerate(sel):
        a = analyse(r); Pd, items, pick3, err, err0 = a["Pd"], a["items"], a["pick3"], a["err"], a["err0"]
        if L == "A": it0 = max([it for it in a["om"] if it in pick3["ep_omit"]], key=lambda t: Pd[t[0]]["ga"][t[1]])
        elif L == "B": it0 = max([it for it in pick3["ep_omit"] if it not in pick3["ue"]] or pick3["ep_omit"], key=lambda t: Pd[t[0]]["ga"][t[1]])
        elif L == "C": it0 = a["dom"]
        else: it0 = pick3["ep_omit"][0]
        P(f"  {L}: sum of first-order contributions {sum(a['contrib'].values()):+.2f} vs |EF error| {err0:.2f}")
        P(f"  {L}: shown {it0}; picks " + "; ".join(f"{k} {v}" for k, v in pick3.items()) + f"; w_ES/w_ED {a['wr']:.2f}; dominant {a['dom']} dist {a['dist'][a['dom']]:.0f}; ue err {err['ue']:.2f}")
        inner = outer[j // NC, j % NC].subgridspec(1, 2, width_ratios=[0.78, 2.7], wspace=0.17)
        ph0, z0 = it0; c, mf, VP = a["c"], a["mf"], a["VP"]; case = mf[ph0]
        g = sitk.GetArrayFromImage(sitk.ReadImage(f"{c['gt']}/{case}.nii.gz"))
        img = sitk.GetArrayFromImage(sitk.ReadImage(f"{c['gt'].replace('labelsTs', 'imagesTs')}/{case}_0000.nii.gz")).astype(float)
        sm = np.load(a["sdir"] + case + ".npz")["softmax"]
        if sm.shape[1:] != g.shape:
            bb = pickle.load(open(a["sdir"] + case + ".pkl", "rb"))["crop_bbox"]; full = np.zeros((sm.shape[0],) + g.shape, np.float32); full[0] = 1
            full[(slice(None),) + tuple(slice(lo, hi) for lo, hi in bb)] = sm; sm = full
        pred = sm.argmax(0); keep = VP[ph0]["keep"]; zz = np.where(keep)[0][z0]
        heart = (g[keep] > 0).any(0) | (pred[keep] > 0).any(0); ys, xs = np.where(heart); m_ = 4
        cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2; h = max(ys.max() - ys.min(), xs.max() - xs.min()) / 2 + m_
        crop = (slice(int(max(cy - h, 0)), int(cy + h)), slice(int(max(cx - h, 0)), int(cx + h)))
        im = img[zz][crop]; lo, hi = np.percentile(im, [1, 99.5])
        ax = fig.add_subplot(inner[0, 0]); ax.imshow(im, cmap="gray", vmin=lo, vmax=hi)
        gr, pr = (g[zz][crop] == 1).astype(float), (pred[zz][crop] == 1).astype(float)
        if gr.any(): ax.contour(gr, [0.5], colors=["#ffd400"], linewidths=1.0)
        if pr.any(): ax.contour(pr, [0.5], colors=["#ff3b8d"], linewidths=1.0, linestyles="--")
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"{ph0}, slice {int(a['dist'][it0]) + 1}", fontsize=7*F, pad=1.5)
        ax.text(0.0, 1.17, f"{L}. " + {"Main error away from the base": "Mid/apical error"}.get(name, name), transform=ax.transAxes, fontsize=8*F, fontweight="bold", ha="left", va="bottom")
        ax = fig.add_subplot(inner[0, 1])
        pa = Pd["ED"]["pa"]; Z = len(pa); first = pa[: Z // 2].sum() >= pa[Z - Z // 2:].sum()
        pos, x = {}, 0
        for ph in ("ED", "ES"):
            n = len(Pd[ph]["pa"])
            for z in (range(n) if first else range(n - 1, -1, -1)): pos[(ph, z)] = x; x += 1
            x += 0.8
        gv = np.array([a["contrib"][it] for it in items]); ymax = max(gv.max(), 0.3); ymin = min(gv.min(), 0.0)
        ax.bar([pos[it] for it in items], gv, width=0.75, color=["#e8508f" if it in a["om"] else "#b8b6ad" for it in items], zorder=2)
        ax.axhline(0, color="#7a786f", lw=0.5)
        rows_ = RULES + ([("ue", "$u_s$ alone", "#b07cc6", "s")] if L == "B" else [])
        span = ymax - ymin; step = 0.2 * span; y0 = ymin - span * 0.34
        ynum = ymin - span * 0.14
        for it in items: ax.text(pos[it], ynum, f"{int(a['dist'][it]) + 1}", fontsize=5.6*F, ha="center", va="center", color="#5f5e58")
        ax.vlines([pos[it] for it in items], y0 - step * (len(rows_) - 1) - step * 0.3, ynum - span * 0.06, color="#e4e3de", lw=0.5, zorder=0)
        for k_, (k, lab_, colr, mk) in enumerate(rows_):
            yv = y0 - step * k_
            ax.scatter([pos[it] for it in pick3[k]], [yv] * 3, s=12*F*F, marker=mk, color=colr, edgecolor="white", linewidth=0.4, zorder=4)
            ax.text(x + 0.1, yv, f"{lab_}", fontsize=6.5*F, va="center", ha="left")
            ax.text(x + 8.6, yv, f"{err[k]:.1f}", fontsize=7*F, va="center", ha="right", fontweight="bold" if k == "ep_omit" else "normal")
        ax.text(x + 8.6, y0 + step * 0.95, "after $k$=3", fontsize=6.3*F, va="center", ha="right", color="#5f5e58")
        ax.text(x + 8.6, ymax, f"before: {err0:.1f}", fontsize=7*F, va="top", ha="right")
        nED = len(Pd["ED"]["pa"])
        ax.text((nED - 1) / 2, ymax * 1.04, "ED (base$\\rightarrow$apex)", ha="center", va="bottom", fontsize=6.5*F)
        ax.text(nED + 0.8 + (len(Pd["ES"]["pa"]) - 1) / 2, ymax * 1.04, f"ES (weight $\\times${a['wr']:.1f})", ha="center", va="bottom", fontsize=6.5*F)
        ax.set_xlim(-0.8, x + 8.8); ax.set_ylim(y0 - step * (len(rows_) - 0.6), ymax * 1.28 + 0.02)
        ax.set_xticks([]); ax.tick_params(axis="y", labelsize=6.5*F, length=1.5, pad=1)
        yt = [0, round(ymax, 1)] + ([round(ymin, 1)] if ymin < -0.2 * ymax else [])
        ax.set_yticks(sorted(set(yt)))
        for s_ in ("top", "right", "bottom"): ax.spines[s_].set_visible(False)
        ax.spines["left"].set_bounds(ymin, ymax)
    leg = [Line2D([], [], color="#ffd400", lw=1.2, label="reference RV"), Line2D([], [], color="#ff3b8d", lw=1.2, ls="--", label="predicted RV")]
    leg += [Patch(color="#b8b6ad", label="slice's signed contribution to the EF error (first order)"), Patch(color="#e8508f", label="same, slice with omitted RV")]
    fig.legend(handles=leg, loc="lower center", ncol=LEGNCOL, fontsize=7*F, frameon=False, bbox_to_anchor=(0.5, -0.01), handlelength=1.2, columnspacing=1.2)
    fig.savefig(FIG + f"fig_cases75_{LAY}.pdf"); fig.savefig(FIG + f"fig_cases75_{LAY}.png", dpi=250); P("saved", FIG + f"fig_cases75_{LAY}.pdf")

P("done")
