"""Pipeline figure of EF-Omit (Fig. 1). usage: python scripts/fig_pipeline.py <out_dir>
Every text is measured after drawing and the script stops if any text leaves its box."""
import sys, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42})
OUT = sys.argv[1] if len(sys.argv) > 1 else "."
W, H = 6.5, 3.2
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 100 * H / W); ax.axis("off")
YT = 100 * H / W
C = {"in": "#e8eef7", "u": "#fbe9d0", "o": "#f9d9de", "w": "#dfefdc", "r": "#ece4f3", "c": "#eeeeee"}
TS, BS = 9.6, 8.8                       # title / body font size
boxes = []                              # (x, y, w, h, [text artists])
def box(x, y, w, h, title, body, col, tall=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4", fc=col, ec="#555555", lw=0.7))
    t = ax.text(x + w / 2, y + h - 2.0, title, ha="center", va="top", fontsize=TS, fontweight="bold")
    n_title = title.count("\n") + 1
    if tall: b = ax.text(x + w / 2, y + (h - 2.0 - 4.4 * n_title) / 2 + 0.5, body, ha="center", va="center", fontsize=BS, linespacing=1.45)
    else: b = ax.text(x + w / 2, y + h - 2.0 - 4.4 * n_title - 1.6, body, ha="center", va="top", fontsize=BS, linespacing=1.45)
    boxes.append((x, y, w, h, [t, b]))
K = dict(arrowstyle="-|>", lw=0.8, color="#333333", shrinkA=0, shrinkB=0, mutation_scale=8)
def arrow(x0, y0, x1, y1): ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=K)
def line(xs, ys): ax.plot(xs, ys, color="#333333", lw=0.8, solid_capstyle="butt")
# columns: network | uncertain/omission | weighting/score | ranking | correction
X0, W0 = 0.4, 13.2
X1, W1 = 16.6, 23.4
X2, W2 = 43.1, 23.4
X3, W3 = 69.7, 14.0
X4, W4 = 86.7, 12.9
RB, RH = 2.0, 18.5
RT = RB + RH + 4.0                          # bottom / top row
TH = RH + 6.0; TY = RB + RH / 2 + 2.0 - 3.0 + 0.0   # tall boxes (network, ranking, correction)
TY = (RB + RT + RH) / 2 - TH / 2
box(X0, TY, W0, TH, "Network\noutput", "softmax maps\nof the ED and\nES stacks", C["in"], tall=True)
box(X1, RT, W1, RH, "Uncertain area", "where RV is predicted:\n$u_s=\\sum_x\\min(p,\\,1-p)\\,\\Delta a$", C["u"])
box(X1, RB, W1, RH, "Omission term", "RV empty, RV in a\nneighbouring slice:\n$o_s=\\rho_n\\,\\bar a_{\\mathrm{nbr}}$", C["o"])
box(X2, RT, W2, RH, "EF weighting", "from predicted volumes:\n$w_{\\mathrm{ES}}=100/V_{\\mathrm{ED}}$\n$w_{\\mathrm{ED}}=100\\,V_{\\mathrm{ES}}/V_{\\mathrm{ED}}^{2}$", C["w"])
box(X2, RB, W2, RH, "Slice score", "$r_s=w_{\\phi(s)}\\max(u_s,o_s)\\,t_s$\n$\\approx$ EF change if\nslice $s$ is corrected", C["r"])
box(X3, TY, W3, TH, "Ranking", "all ED and ES\nslices by $r_s$;\nreview the\ntop $k$", C["r"], tall=True)
box(X4, TY, W4, TH, "Correction", "reader fixes\nthe $k$ slices;\nEF is\nrecomputed", C["c"], tall=True)
yN = TY + TH / 2
arrow(X0 + W0, yN + 4, X1 - 0.3, RT + RH / 2); arrow(X0 + W0, yN - 4, X1 - 0.3, RB + RH / 2)
line([X0 + W0 / 2, X0 + W0 / 2], [TY + TH, YT - 1.2]); line([X0 + W0 / 2, X2 + W2 / 2], [YT - 1.2, YT - 1.2]); arrow(X2 + W2 / 2, YT - 1.2, X2 + W2 / 2, RT + RH + 0.2)
arrow(X1 + W1, RT + RH / 2, X2 - 0.3, RB + RH * 0.75)      # u_s -> score
arrow(X1 + W1, RB + RH / 2, X2 - 0.3, RB + RH / 2)          # o_s -> score
arrow(X2 + W2 / 2, RT - 0.2, X2 + W2 / 2, RB + RH + 0.2)    # weights -> score
arrow(X2 + W2, RB + RH / 2, X3 - 0.3, yN - 3); arrow(X3 + W3, yN, X4 - 0.3, yN)
fig.canvas.draw(); R = fig.canvas.get_renderer(); inv = ax.transData.inverted(); bad = []
for (x, y, w, h, ts) in boxes:
    for t in ts:
        (x0, y0), (x1, y1) = inv.transform(t.get_window_extent(R).get_points())
        if x0 < x + 1.2 or x1 > x + w - 1.2 or y0 < y + 1.0 or y1 > y + h - 0.8:
            bad.append((t.get_text().split("\n")[0], round(x0 - x, 1), round(x + w - x1, 1), round(y0 - y, 1), round(y + h - y1, 1)))
if bad: print("TEXT OUTSIDE BOX (name, left gap, right gap, bottom gap, top gap):"); [print("  ", b) for b in bad]; sys.exit(1)
os.makedirs(OUT, exist_ok=True)
for ext in ("pdf", "png"): fig.savefig(f"{OUT}/fig_pipeline.{ext}", dpi=220)
print("saved", OUT)
