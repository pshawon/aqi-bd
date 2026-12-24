"""Extra thesis figures and tables (plots only, no training) -> figures/thesis/, paper/tables/."""
import glob, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from make_figures import S1, S2, S3, INK, INK2, GRID  # same style and validated palette
from aqi_pipeline import load, make_features, MULTI_BINS, PROPOSED

OUT = "figures/thesis"
plt.rcParams["axes.axisbelow"] = True  # grid behind the bars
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


# ---------------------------------------------------------------- extended thesis (data analysis + result diagnostics)
SEASONS = {"Winter (Dec--Feb)": (12, 1, 2), "Pre-monsoon (Mar--May)": (3, 4, 5),
           "Monsoon (Jun--Sep)": (6, 7, 8, 9), "Post-monsoon (Oct--Nov)": (10, 11)}
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
CAMS_UPGRADE = pd.Timestamp("2024-11-12")  # IFS cycle 49R1 replaced 48R1 (ECMWF announcement)
# Vote-XLCL confusion matrices, seed 96, as printed in results/cm_*.png (rows = true); checked against the CSVs below
CM = {"binary_imbalanced": [[14743, 785], [644, 7188]], "binary_smote": [[14469, 1059], [402, 7430]],
      "multi_imbalanced": [[2153, 231, 0, 0, 0], [472, 6669, 520, 2, 0], [0, 737, 3969, 775, 0], [0, 0, 713, 6825, 22], [0, 0, 0, 191, 81]],
      "multi_smote": [[2273, 111, 0, 0, 0], [858, 6234, 570, 1, 0], [0, 688, 3973, 820, 0], [0, 0, 636, 6783, 141], [0, 0, 0, 51, 221]]}


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png"); plt.close(fig)


def rows(name, lines):
    open(f"paper/tables/{name}.tex", "w").write("\n".join(l + " \\\\" for l in lines) + "\n")


def category(aqi):
    return pd.cut(aqi, MULTI_BINS, labels=False).astype(int)


def prf(cm):
    cm = np.asarray(cm); d = np.diag(cm); p, r = d / cm.sum(0), d / cm.sum(1)
    return p, r, 2 * p * r / (p + r)


def check_cm():
    """The matrices above were read from images: they must reproduce the accuracy and macro-F1 in the CSVs."""
    for tag, cm in CM.items():
        t = pd.read_csv(f"results/table_{tag}.csv", index_col=0).loc[PROPOSED]; cm = np.array(cm)
        assert abs(np.trace(cm) / cm.sum() - t.Acc) < 6e-5 and abs(prf(cm)[2].mean() - t.MacroF1) < 6e-5, tag


def aqi_hist(df):
    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    ax.hist(df.AQI_Level, bins=np.arange(0, 301, 5), color=S1, edgecolor="white", lw=0.4)
    for v in (50, 100, 150, 200): ax.axvline(v, color=INK2, lw=0.8, ls="--")
    for x, t in zip((25, 75, 125, 175, 250), SHORT):
        ax.text(x, 1.01, t, transform=ax.get_xaxis_transform(), ha="center", fontsize=6.5, color=INK2)
    ax.set_xlabel("Daily mean US AQI"); ax.set_ylabel("District-days"); ax.set_xlim(0, 300); save(fig, "aqi_histogram")


def pm_vs_aqi(df):
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    hb = ax.hexbin(df["PM2.5"], df.AQI_Level, gridsize=60, extent=(0, 200, 0, 260), bins="log", mincnt=1, cmap="Blues")
    ax.plot([0, 12, 35.4, 55.4, 150.4, 200], [0, 50, 100, 150, 200, 249.6], color=S2, lw=2, label="EPA curve, pre-2024 breakpoints")
    cb = fig.colorbar(hb, ax=ax, shrink=0.85); cb.set_label("District-days (log)"); cb.outline.set_visible(False)
    ax.set_xlim(0, 200); ax.set_ylim(0, 260); ax.legend(loc="lower right", fontsize=6.5)
    ax.set_xlabel("Daily mean PM2.5 (µg/m³)"); ax.set_ylabel("Daily mean US AQI"); save(fig, "pm25_vs_aqi")


def time_series(df):
    fig, axes = plt.subplots(3, 1, figsize=(6.5, 5.0), sharex=True, sharey=True)
    for ax, d in zip(axes, ("Rajshahi", "Dhaka", "Rangamati")):
        x = df[df.District == d]; ax.plot(x.Date, x.AQI_Level, color=S1, lw=0.7)
        ax.axhline(150, color=S2, lw=1, ls="--"); ax.set_title(d, fontsize=8, loc="left"); ax.set_ylabel("US AQI")
    axes[0].text(df.Date.max(), 155, "150", fontsize=6.5, color=INK2, va="bottom")
    axes[0].set_ylim(0, 310); fig.tight_layout(); save(fig, "time_series")


def season_stack(df):
    c = category(df.AQI_Level); s = np.array([[(c[df.Date.dt.month.isin(m)] == k).mean() * 100 for k in range(5)] for m in SEASONS.values()])
    fig, ax = plt.subplots(figsize=(6.3, 2.5)); left = np.zeros(4)
    for k, col in enumerate(("#dbe8f8", "#a9caf0", "#6ea6e6", "#257de0", "#0f3f7a")):  # ordinal classes: one hue, light to dark
        ax.barh(range(4), s[:, k], left=left, color=col, height=0.62, edgecolor="white", lw=1.2, label=SHORT[k])
        for i in range(4):
            if s[i, k] > 6: ax.text(left[i] + s[i, k] / 2, i, f"{s[i, k]:.0f}", ha="center", va="center", fontsize=7, color="white" if k > 2 else INK)
        left += s[:, k]
    ax.set_yticks(range(4)); ax.set_yticklabels([n.replace("--", "–") for n in SEASONS]); ax.invert_yaxis(); ax.set_xlim(0, 100)
    ax.set_xlabel("Share of district-days (%)"); ax.grid(False); ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.45, 1.0), fontsize=6.5)
    save(fig, "season_classes")


def weather_response(f):
    dry = f[f.target_date.dt.month.isin([11, 12, 1, 2, 3])]; fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6))
    r = pd.cut(dry.Rainfall_mm, [-1, 0.1, 1, 5, 10, 20, 1000], labels=["≤0.1", "0.1–1", "1–5", "5–10", "10–20", ">20"])
    ch = (dry.target_aqi - dry.AQI_Level).groupby(r, observed=True).mean()
    w = pd.cut(dry.Max_Wind_Speed_kmh, [0, 8, 11, 14, 17, 20, 100], labels=["≤8", "8–11", "11–14", "14–17", "17–20", ">20"])
    nx = dry.target_aqi.groupby(w, observed=True).mean()
    for ax, d, xl, yl, t in ((axes[0], ch, "Today's rainfall (mm)", "Mean AQI change to next day", "(a) Rain"),
                             (axes[1], nx, "Today's max wind (km/h)", "Mean next-day AQI", "(b) Wind")):
        b = ax.bar(range(len(d)), d.values, color=S1, width=0.6); ax.bar_label(b, fmt="%.1f", fontsize=6.5, padding=2, color=INK)
        ax.set_xticks(range(len(d))); ax.set_xticklabels(d.index, fontsize=6.5); ax.set_xlabel(xl); ax.set_ylabel(yl)
        ax.set_title(t, fontsize=8); ax.grid(axis="x", visible=False); ax.margins(y=0.15)
    axes[0].axhline(0, color=INK2, lw=0.8); fig.tight_layout(); save(fig, "weather_response")
    print("rain", ch.round(1).to_dict(), r.value_counts().to_dict(), "\nwind", nx.round(1).to_dict(), w.value_counts().to_dict())


def acf(df):
    anom = df.AQI_Level - df.groupby(["District", df.Date.dt.to_period("M")]).AQI_Level.transform("mean"); L = range(1, 31)
    f_ = lambda s: [s.groupby(df.District).apply(lambda x: x.autocorr(k)).mean() for k in L]
    fig, ax = plt.subplots(figsize=(5.4, 2.6))
    ax.plot(L, f_(df.AQI_Level), color=S1, lw=2, marker="o", ms=3, label="AQI")
    ax.plot(L, f_(anom), color=S2, lw=2, marker="o", ms=3, label="AQI minus its district-month mean")
    ax.axhline(0, color=INK2, lw=0.8); ax.set_xlabel("Lag (days)"); ax.set_ylabel("Mean autocorrelation"); ax.legend(); save(fig, "autocorrelation")


def transitions(f):
    n = pd.crosstab(category(f.AQI_Level), f.y_multi).reindex(columns=range(5), fill_value=0).values; s = n / n.sum(1, keepdims=True) * 100
    fig, ax = plt.subplots(figsize=(4.4, 3.4)); ax.imshow(s, cmap="Blues", vmin=0, vmax=100); ax.grid(False)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{s[i, j]:.1f}%\n({n[i, j]:,})", ha="center", va="center", fontsize=6, color="white" if s[i, j] > 55 else INK)
    ax.set_xticks(range(5)); ax.set_xticklabels(SHORT, fontsize=6.5); ax.set_yticks(range(5)); ax.set_yticklabels(SHORT, fontsize=6.5)
    ax.set_xlabel("Category on day t+1"); ax.set_ylabel("Category on day t"); save(fig, "transition_matrix")


def episodes(df):
    """Runs of consecutive days with AQI > 150 within a district."""
    b = df.AQI_Level > 150; run = (b != b.groupby(df.District).shift()).cumsum()
    n = b[b].groupby(run[b]).size(); edges = [0, 1, 2, 3, 6, 13, 29, 1000]; lab = ["1", "2", "3", "4–6", "7–13", "14–29", "≥30"]
    k = pd.cut(n, edges, labels=lab); fig, ax = plt.subplots(figsize=(5.4, 2.6)); x = np.arange(7)
    for i, (v, c, l) in enumerate(((k.value_counts(normalize=True), S1, "Share of episodes"), (n.groupby(k, observed=False).sum() / n.sum(), S2, "Share of unhealthy days"))):
        h = ax.bar(x + (i - 0.5) * 0.38, v.reindex(lab) * 100, 0.35, color=c, label=l); ax.bar_label(h, fmt="%.0f", fontsize=6.5, padding=1, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_xlabel("Episode length (days)"); ax.set_ylabel("%"); ax.grid(axis="x", visible=False); ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    save(fig, "episodes")


def cams_break(df):
    r = (df["PM2.5"] / df.PM10).groupby(df.Date).median(); m = df.groupby(df.Date.dt.to_period("M"))[["PM2.5", "PM10"]].mean(); m.index = m.index.to_timestamp() + pd.Timedelta(days=14)
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 4.2), sharex=True)
    axes[0].plot(r.index, r, color=S1, lw=0.8); axes[0].set_ylabel("Median PM2.5/PM10"); axes[0].set_title("(a) Daily ratio across districts", fontsize=8, loc="left")
    for c, col in (("PM2.5", S1), ("PM10", S2)): axes[1].plot(m.index, m[c], color=col, lw=2, marker="o", ms=3, label=c)
    axes[1].legend(ncol=2); axes[1].set_ylabel("Monthly mean (µg/m³)"); axes[1].set_title("(b) Monthly concentrations", fontsize=8, loc="left")
    for ax in axes: ax.axvline(CAMS_UPGRADE, color=INK, lw=1, ls="--")
    axes[0].text(CAMS_UPGRADE - pd.Timedelta(days=8), 0.95, "12 Nov 2024", fontsize=6.5, ha="right"); fig.tight_layout(); save(fig, "cams_break")
    post = df.Date > CAMS_UPGRADE; q = (df["PM2.5"] / df.PM10); print("ratio before/after", q[~post].median().round(3), q[post].median().round(3))


def split_timeline():
    fig, ax = plt.subplots(figsize=(6.5, 1.9)); ax.axis("off"); ax.set_xlim(-0.95, 3.05); ax.set_ylim(-0.2, 3.1)
    for y, lab, parts in ((2, "Design and tuning", ((0, 1, "Train: 2023", S1), (1, 1, "Validate: 2024", S3))), (1, "Final evaluation", ((0, 2, "Train: 2023–2024 (46,336 samples)", S1), (2, 1, "Test: 2025 (23,360)", S2)))):
        ax.text(-0.05, y + 0.3, lab, ha="right", va="center", fontsize=7.5, color=INK)
        for x, w, t, c in parts:
            ax.barh(y + 0.3, w - 0.02, left=x, height=0.6, color=c, alpha=0.25, edgecolor=c); ax.text(x + w / 2, y + 0.3, t, ha="center", va="center", fontsize=7.5, color=INK)
    ax.text(2.5, 2.3, "2025 not used", ha="center", va="center", fontsize=7.5, color=INK2, style="italic")
    for i in range(4): ax.text(i, 0.55, f"Jan {2023 + i}", ha="center", fontsize=7, color=INK2)
    save(fig, "split_timeline")


def persistence_diag(f):
    te = f[f.target_date.dt.year == 2025]; c = category(te.AQI_Level); ok5 = c == te.y_multi; ok2 = (te.AQI_Level > 150) == (te.target_aqi > 150)
    mo = te.target_date.dt.month; dist = pd.concat([(te.target_aqi - b).abs() for b in (50, 100, 150, 200)], axis=1).min(axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.7), gridspec_kw=dict(width_ratios=[1.5, 1]))
    for v, col, l in ((ok2, S1, "Binary"), (ok5, S2, "Five-class")): axes[0].plot(range(1, 13), v.groupby(mo).mean() * 100, color=col, lw=2, marker="o", ms=4, label=l)
    axes[0].set_xticks(range(1, 13)); axes[0].set_xticklabels(MONTHS, fontsize=6.5); axes[0].set_ylabel("Persistence accuracy (%)"); axes[0].set_ylim(50, 102); axes[0].legend(loc="lower center", ncol=2); axes[0].set_title("(a) By month of 2025", fontsize=8)
    g = pd.cut(dist, [-1, 5, 10, 15, 20, 1000], labels=["0–5", "5–10", "10–15", "15–20", ">20"]); v = ok5.groupby(g, observed=True).mean() * 100
    h = axes[1].bar(range(5), v, color=S1, width=0.6); axes[1].bar_label(h, fmt="%.0f", fontsize=6.5, padding=1, color=INK); axes[1].set_xticks(range(5)); axes[1].set_xticklabels(v.index, fontsize=6.5)
    axes[1].set_xlabel("Distance of next-day AQI\nto nearest class boundary"); axes[1].set_title("(b) Five-class, by distance", fontsize=8); axes[1].grid(axis="x", visible=False); axes[1].set_ylim(0, 105)
    fig.tight_layout(); save(fig, "persistence_diagnostics"); print("dist share", g.value_counts(normalize=True).round(3).to_dict())
    return pd.crosstab(c, te.y_multi).values


def per_class(cmp_):
    s = {"Persistence": prf(cmp_), "Vote-XLCL, imbalanced": prf(CM["multi_imbalanced"]), "Vote-XLCL, SMOTE": prf(CM["multi_smote"])}
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.7), sharey=True); x = np.arange(5)
    for ax, i, t in zip(axes, range(3), ("(a) Precision", "(b) Recall", "(c) F1")):
        for k, ((n, v), col) in enumerate(zip(s.items(), (S3, S1, S2))): ax.bar(x + (k - 1) * 0.27, v[i], 0.24, color=col, label=n)
        ax.set_xticks(x); ax.set_xticklabels(SHORT, fontsize=5.8); ax.set_title(t, fontsize=8); ax.grid(axis="x", visible=False); ax.set_ylim(0, 1)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.07)); fig.tight_layout(); save(fig, "per_class")
    names = ["Good", "Moderate", "USG", "Unhealthy", "Very Unhealthy+"]
    rows("per_class", [f"{names[k]} & " + " & ".join(f"{v[i][k]:.3f}" for v in s.values() for i in range(3)) for k in range(5)])


def seed_tables():
    dirs = sorted(glob.glob("results/seed_*/"), key=lambda d: int(d.split("_")[-1].strip("/")))
    return {t: pd.concat({int(d.split("_")[-1].strip("/")): pd.read_csv(f"{d}table_{t}.csv", index_col=0) for d in dirs}) for t in TAGS}


def rank_heatmap(S):
    r = pd.concat({(t, s): S[t].loc[s].Acc.rank(ascending=False, method="min") for t in TAGS for s in S[t].index.levels[0]}, axis=1)
    r = r.loc[r.mean(axis=1).sort_values().index]; fig, ax = plt.subplots(figsize=(6.8, 3.9)); ax.imshow(r, cmap="Blues_r", vmin=1, vmax=17, aspect="auto"); ax.grid(False)
    for i in range(r.shape[0]):
        for j in range(20): ax.text(j, i, int(r.iloc[i, j]), ha="center", va="center", fontsize=6, color="white" if r.iloc[i, j] < 8 else INK)
    ax.set_yticks(range(len(r))); ax.set_yticklabels([m.replace(" (proposed)", "*") for m in r.index], fontsize=7); ax.set_xticks(range(20)); ax.set_xticklabels([c[1] for c in r.columns], fontsize=5.5, rotation=45)
    for j in (4.5, 9.5, 14.5): ax.axvline(j, color="white", lw=4)
    for j, t in zip((2, 7, 12, 17), ("Binary, imbalanced", "Binary, SMOTE", "Five-class, imbalanced", "Five-class, SMOTE")): ax.text(j, -0.8, t, ha="center", fontsize=7)
    ax.set_xlabel("Seed"); save(fig, "rank_heatmap")
    rows("mean_rank", [f"{m.replace(' (proposed)', '$^\\ast$')} & " + " & ".join(f"{r.loc[m, t].mean():.1f}" for t in TAGS) + f" & {r.loc[m].mean():.1f} & {int((r.loc[m] <= 2).sum())} & {int((r.loc[m] == 1).sum())}" for m in r.index])


def skill(S):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1))
    for ax, tk, t in zip(axes, ("binary", "multi"), ("(a) Binary", "(b) Five-class")):
        v = pd.DataFrame({b: S[f"{tk}_{b}"].MCC.groupby(level=1).mean() for b in ("imbalanced", "smote")}); v = (v - v.loc["Persistence"]).drop("Persistence").sort_values("smote"); y = np.arange(len(v))
        ax.barh(y + 0.2, v.imbalanced, 0.36, color=S1, label="Imbalanced"); ax.barh(y - 0.2, v.smote, 0.36, color=S2, label="SMOTE"); ax.axvline(0, color=INK2, lw=0.8)
        ax.set_yticks(y); ax.set_yticklabels([m.replace(" (proposed)", "*") for m in v.index]); ax.grid(axis="y", visible=False); ax.set_title(t, fontsize=8); ax.set_xlabel("MCC gain over persistence"); print(tk, v.round(3).to_dict())
    fig.tight_layout(); fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0)); save(fig, "mcc_gain")


def cost(S):
    t = pd.DataFrame({k: S[k].FitSec.groupby(level=1).mean() for k in TAGS}).drop("Persistence").sort_values("multi_smote")
    rows("fit_time", [f"{m.replace(' (proposed)', '$^\\ast$')} & " + " & ".join(f"{x:.1f}" if x >= 0.05 else "$<$0.1" for x in r) for m, r in zip(t.index, t.values)])
    a = S["multi_smote"].Acc.groupby(level=1).mean(); fig, ax = plt.subplots(figsize=(5.4, 3.0)); left = {"LR", "GNB", "LGBM", "MLP", "CB"}
    for m in t.index:
        ax.scatter(max(t.multi_smote[m], 0.01), a[m], color=S2 if m == PROPOSED else S1, s=26, zorder=3)
        ax.annotate(m.replace(" (proposed)", "*"), (max(t.multi_smote[m], 0.01), a[m]), xytext=(-6 if m in left else 6, {"XGB": 4}.get(m, -2)), textcoords="offset points", ha="right" if m in left else "left", fontsize=6.5)
    ax.set_xscale("log"); ax.set_xlim(0.004, 3000); ax.set_xlabel("Mean training time (s, log scale)"); ax.set_ylabel("Mean accuracy"); save(fig, "cost_accuracy")


def tuning_lr():
    t = pd.read_csv("results/tuning_log.csv"); fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6))
    for ax, tk, ti in zip(axes, ("binary", "multi"), ("(a) Binary", "(b) Five-class")):
        for m, c in (("LGBM", S1), ("XGB", S2)): d = t[(t.task == tk) & (t.model == m)]; ax.scatter(d.learning_rate, d.val_MCC, s=18, color=c, label=m)
        ax.set_xscale("log"); ax.set_xticks([0.01, 0.02, 0.05, 0.1, 0.2]); ax.set_xticklabels(["0.01", "0.02", "0.05", "0.1", "0.2"]); ax.minorticks_off()
        ax.set_xlabel("Learning rate (log)"); ax.set_ylabel("Validation MCC (2024)"); ax.set_title(ti, fontsize=8)
    axes[1].legend(); fig.tight_layout(); save(fig, "tuning_learning_rate")


def data_tables(df):
    V = ["AQI_Level", "PM2.5", "PM10", "Avg_Temperature_C", "Rainfall_mm", "Max_Wind_Speed_kmh"]
    line = lambda n, d: f"{n} & " + " & ".join(f"{d[v].mean():.1f}" for v in V) + f" & {(d.AQI_Level > 150).mean() * 100:.1f}"
    mo = df.Date.dt.month
    rows("season_stats", [line(n, df[mo.isin(m)]) for n, m in SEASONS.items()])
    rows("month_stats", [line(MONTHS[k - 1], df[mo == k]) for k in range(1, 13)])
    rows("year_stats", [line(y, d) for y, d in df.groupby(df.Date.dt.year)])
    g = df.groupby("District"); t = pd.DataFrame({"lat": g.Latitude.first(), "lon": g.Longitude.first(), "pm": g["PM2.5"].mean(), "pm10": g.PM10.mean(), "aqi": g.AQI_Level.mean(), "mx": g.AQI_Level.max(), "rain": g.Rainfall_mm.sum() / 3})
    for k, m in (("unh", None), ("win", (12, 1, 2))): d = df if m is None else df[mo.isin(m)]; t[k] = (d.AQI_Level > 150).groupby(d.District).mean() * 100
    t = t.sort_values("unh", ascending=False)
    rows("districts", [f"{i} & {n} & {r.lat:.2f} & {r.lon:.2f} & {r.pm:.1f} & {r.pm10:.1f} & {r.aqi:.1f} & {r.mx:.0f} & {r.unh:.1f} & {r.win:.1f} & {r.rain:.0f}" for i, (n, r) in enumerate(t.iterrows(), 1)])


def per_seed_table(S):
    for tk in ("binary", "multi"):
        L = []
        for b, bn in (("imbalanced", "Imbalanced"), ("smote", "SMOTE")):
            for m in (PROPOSED, "XGB", "LGBM"):
                for s in (96, 7, 42, 123, 2025):
                    r = S[f"{tk}_{b}"].loc[(s, m)]; p = r.McNemar_p; q = "--" if m == PROPOSED else "$<$0.001" if p < 0.001 else f"{p:.3f}"
                    L.append(f"{bn} & {m.replace(' (proposed)', '$^\\ast$')} & {s} & {r.Acc:.4f} & {r.MacroF1:.4f} & {r.MCC:.4f} & {r.AUC:.4f} & {q}")
        rows(f"per_seed_{tk}", L)


def extended(df, f):
    check_cm(); S = seed_tables()
    aqi_hist(df); pm_vs_aqi(df); time_series(df); season_stack(df); weather_response(f); acf(df); transitions(f); episodes(df); cams_break(df)
    split_timeline(); per_class(persistence_diag(f)); rank_heatmap(S); skill(S); cost(S); tuning_lr(); data_tables(df); per_seed_table(S)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    df = load(); f, _ = make_features(df)
    correlation(df); box_by_class(f); district_month(df); year_share(f); tuning(); seed_stability(); mcnemar_table()
    extended(df, f)
    print(sorted(os.listdir(OUT)))
