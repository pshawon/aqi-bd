"""Paper figures (diagrams + data plots) -> figures/. Run after aqi_pipeline.py."""
import json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from aqi_pipeline import load, make_features, MULTI_LABELS, PROPOSED

OUT = "figures"
S1, S2, S3 = "#257de0", "#f47230", "#00b894"   # validated categorical slots 1-3
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight"})


def box(ax, x, y, w, h, text, fc="#f3f7fd", ec=S1, fs=7):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fc, ec=ec, lw=1))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=INK)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9))


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.0, 2.3)); ax.set_xlim(-0.1, 9.6); ax.set_ylim(0.1, 3.1); ax.axis("off")
    top = [(0.9, "64 district CSVs\n2023-2025\n70,144 rows"), (2.8, "Duplicate check,\nsort by\ndistrict & date"),
           (4.7, "Features: lags 1-2,\nrolling 3/7-day,\nweather, season"),
           (6.6, "Target: AQI at t+1\nbinary (>150),\n5 EPA classes"),
           (8.6, "Chronological split\ntrain 2023-24\ntest 2025")]
    bot = [(8.6, "Standardise\n(fit on train)"), (6.6, "SMOTE on\ntrain only\n(vs. imbalanced)"),
           (4.7, "12 ML models\n+ Stack-LDXR\n+ Vote-XLCL"),
           (2.8, "Acc, P, R, F1,\nMacro-F1, FPR,\nMCC, kappa, AUC"), (0.9, "McNemar test\nconfusion, ROC,\nSHAP")]
    for i, (x, t) in enumerate(top):
        box(ax, x, 2.4, 1.8, 1.15, t, fs=6)
        if i: arrow(ax, top[i - 1][0] + 0.9, 2.4, x - 0.9, 2.4)
    arrow(ax, 8.6, 1.87, 8.6, 1.33)
    for i, (x, t) in enumerate(bot):
        box(ax, x, 0.8, 1.8, 1.15, t, fc="#fff4ee" if i in (1, 2) else "#f3f7fd", ec=S2 if i in (1, 2) else S1, fs=6)
        if i: arrow(ax, bot[i - 1][0] - 0.9, 0.8, x + 0.9, 0.8)
    fig.savefig(f"{OUT}/fig1_pipeline.png"); plt.close(fig)


def fig_voting():
    fig, ax = plt.subplots(figsize=(3.5, 2.6)); ax.set_xlim(0, 6.4); ax.set_ylim(0, 5); ax.axis("off")
    box(ax, 0.8, 2.5, 1.3, 1.2, "Features\nat day t\n(27)")
    names = ["XGBoost", "LightGBM", "CatBoost", "Logistic\nRegression"]
    ys = [4.3, 3.1, 1.9, 0.7]
    for n, y in zip(names, ys):
        box(ax, 2.75, y, 1.5, 0.85, n, fc="#fff4ee", ec=S2)
        arrow(ax, 1.45, 2.5, 2.0, y)
        arrow(ax, 3.5, y, 4.5, 2.5)
        ax.text(4.0, (y + 2.5) / 2 + 0.15, "$p_k$", fontsize=6, color=INK2, ha="center")
    box(ax, 5.45, 2.5, 1.8, 1.6, "Soft vote\n$\\bar{p}=\\frac{1}{4}\\sum_k p_k$\n$\\hat{y}=\\arg\\max\\ \\bar{p}$")
    fig.savefig(f"{OUT}/fig2_vote_xlcl.png"); plt.close(fig)


def fig_map(df):
    g = df.groupby("District").agg(lat=("Latitude", "first"), lon=("Longitude", "first"),
                                   aqi=("AQI_Level", "mean"), unh=("AQI_Level", lambda s: (s > 150).mean() * 100))
    fig, ax = plt.subplots(figsize=(3.5, 3.6))
    sc = ax.scatter(g.lon, g.lat, c=g.unh, cmap="Blues", s=55, edgecolor=INK2, lw=0.5, vmin=0)
    for d in g.unh.nlargest(4).index.tolist() + g.unh.nsmallest(3).index.tolist():
        east = g.lon[d] > 91.3  # label to the left near the right edge
        ax.annotate(d, (g.lon[d], g.lat[d]), xytext=(-5 if east else 5, 4), textcoords="offset points",
                    fontsize=6, color=INK, ha="right" if east else "left")
    cb = fig.colorbar(sc, ax=ax, shrink=0.8); cb.set_label("Days with AQI > 150 (%)"); cb.outline.set_visible(False)
    ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)"); ax.set_aspect("equal")
    fig.savefig(f"{OUT}/fig_district_map.png"); plt.close(fig)


def fig_monthly(df):
    m = df.assign(y=df.Date.dt.year, mo=df.Date.dt.month).groupby(["y", "mo"]).AQI_Level.mean().unstack(0)
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    for col, c in zip(m.columns, (S1, S2, S3)):
        ax.plot(m.index, m[col], color=c, lw=2, marker="o", ms=3, label=str(col))
    for v, lab in ((50, "Good | Moderate"), (100, "Moderate | USG"), (150, "USG | Unhealthy")):
        ax.axhline(v, color=INK2, lw=0.7, ls="--", zorder=0)
        ax.text(9.3, v + 2, lab, fontsize=5.5, color=INK2, va="bottom", ha="center")
    ax.set_xticks(range(1, 13)); ax.set_xticklabels("JFMAMJJASOND")
    ax.set_xlabel("Month"); ax.set_ylabel("Mean US AQI (64 districts)"); ax.set_ylim(30, 185)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.savefig(f"{OUT}/fig_monthly_aqi.png"); plt.close(fig)


def fig_classes():
    c = json.load(open("results/summary.json"))["class_counts"]
    series = [("Train (imbalanced)", c["multi_imbalanced"]["train"], S1),
              ("Train (SMOTE)", c["multi_smote"]["train"], S2), ("Test 2025", c["multi_imbalanced"]["test"], S3)]
    x = np.arange(len(MULTI_LABELS)); w = 0.26
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    for i, (lab, v, col) in enumerate(series):
        ax.bar(x + (i - 1) * w, v, w * 0.92, color=col, label=lab)
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(["Good", "Moderate", "USG", "Unhealthy", "V.Unh.+"], fontsize=6.5)
    ax.set_ylabel("District-days (log)"); ax.set_ylim(100, 3e4)
    ax.legend(fontsize=6, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0)); ax.grid(axis="x", visible=False)
    fig.savefig(f"{OUT}/fig_class_distribution.png"); plt.close(fig)


def fig_compare():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))  # separate y labels: model order differs per task
    for ax, task, title in zip(axes, ("binary", "multi"), ("(a) Binary", "(b) Multi-class (5)")):
        a = pd.read_csv(f"results/table_{task}_imbalanced.csv", index_col=0)["MacroF1"]
        b = pd.read_csv(f"results/table_{task}_smote.csv", index_col=0)["MacroF1"]
        order = b.sort_values().index; y = np.arange(len(order))
        ax.hlines(y, a[order], b[order], color=GRID, lw=2, zorder=1)
        ax.scatter(a[order], y, color=S1, s=22, zorder=2, label="Imbalanced")
        ax.scatter(b[order], y, color=S2, s=22, zorder=3, label="SMOTE")
        ax.set_yticks(y); ax.set_yticklabels([o.replace(" (proposed)", "*") for o in order])
        ax.set_title(title, fontsize=8, color=INK); ax.set_xlabel("Macro-F1 (test 2025)"); ax.grid(axis="y", visible=False)
    axes[1].legend(loc="upper left"); fig.subplots_adjust(wspace=0.45)
    fig.savefig(f"{OUT}/fig_model_comparison.png"); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    df = load()
    fig_pipeline(); fig_voting(); fig_map(df); fig_monthly(df); fig_classes(); fig_compare()
    print(sorted(os.listdir(OUT)))


def latex_tables():
    """results/table_*.csv -> paper/tables/*.tex (best value per column in bold)."""
    os.makedirs("paper/tables", exist_ok=True)
    cols = ["Acc", "P", "R", "F1", "MacroF1", "FPR", "MCC", "CK", "AUC"]
    for tag in ("binary_imbalanced", "binary_smote", "multi_imbalanced", "multi_smote"):
        t = pd.read_csv(f"results/table_{tag}.csv", index_col=0)[cols]
        best = {c: (t[c].min() if c == "FPR" else t[c].max()) for c in cols}
        lines = []
        for name, r in t.iterrows():
            cells = [(f"\\textbf{{{r[c]:.3f}}}" if f"{r[c]:.3f}" == f"{best[c]:.3f}" else f"{r[c]:.3f}") for c in cols]
            label = name.replace(" (proposed)", "$^\\ast$")
            lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
        open(f"paper/tables/{tag}.tex", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    latex_tables()
