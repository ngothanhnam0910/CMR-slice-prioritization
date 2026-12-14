"""Paper Fig. 2: mean RV EF error vs review budget per dataset group (data: qc/fig_budget_rows.csv)."""
import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = pd.read_csv("@OUT_DIR@/qc/fig_budget_rows.csv")
KS = [1, 2, 3, 4, 5, 6, 8]
T = {"G1": "G1 ACDC test\n(trained on ACDC)", "G2": "G2 M&Ms-1\n(trained on ACDC)", "G3": "G3 M&Ms-2\n(trained on ACDC)", "G4": "G4 M&Ms-1 official test\n(trained on M&Ms-1)", "G5": "G5 M&Ms-2 official test\n(trained on M&Ms-2)"}
R = [("conf_ne", "Confidence", "#eb6834", "s", 1.4), ("S_max", "Sander-style", "#eda100", "D", 1.4), ("R_logit", "Ruckli-style", "#1baf7a", "^", 1.4),
     ("ue", "Uncertain area $u_s$", "#9b6fc0", "x", 1.2), ("basal_first", "Basal-first", "#e87ba4", "v", 1.4), ("ep_omit", "EF-Omit (ours)", "#2a78d6", "o", 2.4)]
plt.rcParams.update({"font.size": 7})
fig, axs = plt.subplots(1, 5, figsize=(7.16, 1.9), sharey=True)
for ax, (g, x) in zip(axs, D.groupby("group")):
    ax.axhline(x.none_EF.mean(), color="#8a8880", ls=":", lw=1.2)
    for key, lab, col, mk, lw in R:
        ax.plot(KS, [x[f"{key}_k{k}_EF"].mean() for k in KS], color=col, marker=mk, ms=3.2, lw=lw*0.75, label=lab, zorder=3 if key == "ep_omit" else 2)
    ax.plot(KS, [x[f"oracle_k{k}_EF"].mean() for k in KS], color="#5f5e58", ls="--", lw=0.9, label="Oracle (reference)")
    ax.axvline(3, color="#d6d4cc", lw=0.8, zorder=0)
    ax.set_title(T[g], fontsize=7); ax.set_xticks(KS); ax.tick_params(labelsize=6.5, length=2); ax.set_xlabel("k", fontsize=7)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axs[0].set_ylabel("RV EF error (points)", fontsize=7)
axs[0].text(8, D[D.group == "G1"].none_EF.mean() + 0.1, "no review", fontsize=6.5, ha="right", va="bottom", color="#5f5e58")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=7, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.02), handlelength=1.6, columnspacing=0.9)
fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=0.6)
fig.savefig("@PAPER_DIR@/figures/budget_curves.pdf", bbox_inches="tight")
fig.savefig("@OUT_DIR@/figures/embc_budget_curves.png", dpi=180, bbox_inches="tight")
print({g: round(x.ep_omit_k3_EF.mean(), 2) for g, x in D.groupby("group")})
