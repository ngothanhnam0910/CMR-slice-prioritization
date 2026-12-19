"""Pipeline figure of EF-Omit (Fig. 1). usage: python scripts/fig_pipeline.py <out_dir>"""
import sys, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8.5})
OUT = sys.argv[1] if len(sys.argv) > 1 else "."
fig, ax = plt.subplots(figsize=(6.6, 2.5)); ax.set_xlim(0, 100); ax.set_ylim(0, 45); ax.axis("off")
C = {"in": "#e8eef7", "u": "#fbe9d0", "o": "#f9d9de", "w": "#dfefdc", "r": "#ece4f3", "c": "#eeeeee"}
def box(x, y, w, h, title, body, col):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.2", fc=col, ec="#555555", lw=0.7))
    ax.text(x + w / 2, y + h - 1.5, title, ha="center", va="top", fontsize=8, fontweight="bold")
    ax.text(x + w / 2, y + h - 6.2, body, ha="center", va="top", fontsize=7.2, linespacing=1.4)
K = dict(arrowstyle="-|>", lw=0.8, color="#333333", shrinkA=0, shrinkB=0)
def arrow(x0, y0, x1, y1): ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=K)
def line(xs, ys): ax.plot(xs, ys, color="#333333", lw=0.8, solid_capstyle="butt")
box(0.5, 10, 13.5, 20, "Network\noutput", "\nsoftmax maps\nof the ED and\nES stacks", C["in"])
box(18, 22, 22, 16, "Uncertain area", "where RV is predicted:\n$u_s=\\sum_x \\min(p,1-p)\\,\\Delta a$", C["u"])
box(18, 1, 22, 16, "Omission detection", "RV empty, LV present,\nRV in a neighbour:\n$o_s=\\rho_n\\,\\bar a_{\\mathrm{nbr}}$", C["o"])
box(45, 22, 22, 16, "EF weighting", "from predicted volumes:\n$w_{\\mathrm{ES}}=100/V_{\\mathrm{ED}}$,\n$w_{\\mathrm{ED}}=100\\,V_{\\mathrm{ES}}/V_{\\mathrm{ED}}^2$", C["w"])
box(45, 1, 22, 16, "Slice score", "$r_s=w_{\\phi(s)}\\,\\max(u_s,o_s)\\,t_s$\n$\\approx$ EF change if\nslice $s$ is corrected", C["r"])
box(70.5, 10, 13.5, 20, "Ranking", "rank all ED\nand ES slices\nby $r_s$;\nreview top $k$", C["r"])
box(86.5, 10, 13.2, 20, "Correction", "reader fixes\nthe $k$ slices;\nthe EF is\nrecomputed", C["c"])
arrow(14.2, 25, 17.8, 30); arrow(14.2, 14, 17.8, 9)
line([7.25, 7.25], [30.2, 42.5]); line([7.25, 56], [42.5, 42.5]); arrow(56, 42.5, 56, 38.2)
arrow(40.2, 28, 50, 17.2); arrow(40.2, 9, 44.8, 9); arrow(56, 21.8, 56, 17.2)
arrow(67.2, 9, 70.3, 14); arrow(84.2, 20, 86.3, 20)
os.makedirs(OUT, exist_ok=True)
for ext in ("pdf", "png"): fig.savefig(f"{OUT}/fig_pipeline.{ext}", bbox_inches="tight", pad_inches=0.02, dpi=200)
print("saved", OUT)
