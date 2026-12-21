"""Extra thesis figures and tables (plots only, no training) -> figures/thesis/, paper/tables/."""
import glob, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from make_figures import S1, S2, S3, INK, INK2, GRID  # same style and validated palette
from aqi_pipeline import load, make_features, MULTI_LABELS, PROPOSED

OUT = "figures/thesis"
SHORT = ["Good", "Moderate", "USG", "Unhealthy", "V.Unh.+"]
TAGS = ("binary_imbalanced", "binary_smote", "multi_imbalanced", "multi_smote")


def correlation(df):
    cols = ["Avg_Temperature_C", "Rainfall_mm", "Max_Wind_Speed_kmh", "PM10", "PM2.5", "AQI_Level"]
    c = df[cols].corr()
    lab = ["Temp", "Rain", "Wind", "PM10", "PM2.5", "AQI"]
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    im = ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(6)); ax.set_xticklabels(lab); ax.set_yticks(range(6)); ax.set_yticklabels(lab); ax.grid(False)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{c.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(c.iloc[i, j]) > 0.6 else INK)
    fig.colorbar(im, ax=ax, shrink=0.8).outline.set_visible(False)
    fig.savefig(f"{OUT}/correlation.png"); plt.close(fig)


def box_by_class(f):
    vars_ = [("PM2.5", "Today's PM2.5 (µg/m³)"), ("Max_Wind_Speed_kmh", "Today's max wind (km/h)"),
             ("Rainfall_mm", "Today's rainfall (mm)"), ("Avg_Temperature_C", "Today's temperature (°C)")]
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.6))
    for ax, (v, lab) in zip(axes.ravel(), vars_):
        data = [f.loc[f.y_multi == k, v].values for k in range(5)]
        ax.boxplot(data, widths=0.55, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor="#dbe8f8", edgecolor=S1), medianprops=dict(color=S2, lw=1.5),
                   whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
        ax.set_xticks(range(1, 6)); ax.set_xticklabels(SHORT, fontsize=6.5); ax.set_ylabel(lab, fontsize=7)
        ax.grid(axis="x", visible=False)
    fig.supxlabel("Next-day AQI category", fontsize=8); fig.tight_layout()
    fig.savefig(f"{OUT}/box_by_class.png"); plt.close(fig)


def district_month(df):
    m = df.assign(mo=df.Date.dt.month).groupby(["District", "mo"]).AQI_Level.mean().unstack()
    m = m.loc[m.mean(1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(6.5, 8.5))
    im = ax.imshow(m, aspect="auto", cmap="Blues")
    ax.set_yticks(range(len(m))); ax.set_yticklabels(m.index, fontsize=5.5)
    ax.set_xticks(range(12)); ax.set_xticklabels("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(), fontsize=7)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.5); cb.set_label("Mean US AQI (2023-2025)"); cb.outline.set_visible(False)
    fig.savefig(f"{OUT}/district_month_heatmap.png"); plt.close(fig)


def year_share(f):
    s = pd.crosstab(f.target_date.dt.year, f.y_multi, normalize="index") * 100
    fig, ax = plt.subplots(figsize=(5.0, 2.6))
    x = np.arange(5); w = 0.26
    for i, (yr, col) in enumerate(zip(s.index, (S1, S2, S3))):
        ax.bar(x + (i - 1) * w, s.loc[yr].values, w * 0.92, color=col, label=str(yr))
    ax.set_xticks(x); ax.set_xticklabels(SHORT); ax.set_ylabel("Share of target days (%)")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0)); ax.grid(axis="x", visible=False)
    fig.savefig(f"{OUT}/class_share_by_year.png"); plt.close(fig)


def tuning():
    t = pd.read_csv("results/tuning_log.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6), sharey=False)
    for ax, task, title in zip(axes, ("binary", "multi"), ("(a) Binary", "(b) Five-class")):
        for model, col in (("LGBM", S1), ("XGB", S2)):
            d = t[(t.task == task) & (t.model == model)].sort_values("iter")
            ax.scatter(d.iter + 1, d.val_MCC, s=10, color=col, alpha=0.5)
            ax.plot(d.iter + 1, d.val_MCC.cummax(), color=col, lw=2, label=f"{model} (best so far)")
        ax.set_title(title, fontsize=8); ax.set_xlabel("Random-search iteration"); ax.set_ylabel("Validation MCC (2024)")
    axes[1].legend(fontsize=6.5, loc="lower right"); fig.tight_layout()
    fig.savefig(f"{OUT}/tuning_progress.png"); plt.close(fig)


def seed_stability():
    models = [PROPOSED, "XGB", "LGBM", "CB", "LR"]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.6))
    for ax, tag in zip(axes, TAGS):
        for k, m in enumerate(models):
            accs = [pd.read_csv(f"{d}/table_{tag}.csv", index_col=0).loc[m, "Acc"] for d in sorted(glob.glob("results/seed_*/"))]
            ax.scatter([k] * len(accs), accs, s=14, color=S2 if m == PROPOSED else S1, zorder=3)
            ax.hlines(np.mean(accs), k - 0.3, k + 0.3, color=INK, lw=1)
        ax.set_xticks(range(len(models))); ax.set_xticklabels(["Vote*", "XGB", "LGBM", "CB", "LR"], rotation=45, fontsize=6.5)
        ax.set_title(tag.replace("_", " "), fontsize=7); ax.grid(axis="x", visible=False); ax.tick_params(axis="y", labelsize=6)
    axes[0].set_ylabel("Test accuracy (5 seeds)"); fig.tight_layout()
    fig.savefig(f"{OUT}/seed_stability.png"); plt.close(fig)


def mcnemar_table():
    """McNemar p-values (seed 96): proposed vs each model, all four settings."""
    ps = {tag: pd.read_csv(f"results/table_{tag}.csv", index_col=0)["McNemar_p"] for tag in TAGS}
    d = pd.DataFrame(ps).drop(index=PROPOSED)
    fmt = lambda p: ("$<$0.001" if p < 0.001 else f"{p:.3f}") + ("" if p < 0.05 else " (n.s.)")
    lines = [f"{m} & " + " & ".join(fmt(d.loc[m, t]) for t in TAGS) + " \\\\" for m in d.index]
    open("paper/tables/mcnemar.tex", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    df = load(); f, _ = make_features(df)
    correlation(df); box_by_class(f); district_month(df); year_share(f); tuning(); seed_stability(); mcnemar_table()
    print(sorted(os.listdir(OUT)))
