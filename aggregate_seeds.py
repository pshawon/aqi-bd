"""Combine results/seed_*/table_*.csv into mean ± std tables.

Writes results/multiseed_<tag>.csv and paper/tables/multiseed_<tag>.tex.
Usage: python aggregate_seeds.py [--root results]
"""
import argparse, glob, os
import pandas as pd

TAGS = ("binary_imbalanced", "binary_smote", "multi_imbalanced", "multi_smote")
COLS = ["Acc", "F1", "MacroF1", "MCC", "CK", "AUC"]


def aggregate(root):
    seeds = sorted(glob.glob(f"{root}/seed_*"))
    assert seeds, f"no {root}/seed_* folders: run aqi_pipeline.py --out {root}/seed_<n> first"
    os.makedirs("paper/tables", exist_ok=True)
    for tag in TAGS:
        runs = [pd.read_csv(f"{s}/table_{tag}.csv", index_col=0) for s in seeds if os.path.exists(f"{s}/table_{tag}.csv")]
        allr = pd.concat(runs, keys=range(len(runs)))
        g = allr.groupby(level=1, sort=False)
        mean, std = g[COLS].mean(), g[COLS].std(ddof=1).fillna(0)
        # in how many seeds is the proposed model significantly different (McNemar p < 0.05)?
        sig = g["McNemar_p"].apply(lambda p: int((p < 0.05).sum()))
        out = pd.concat({"mean": mean, "std": std}, axis=1)
        out[("n_seeds", "")] = len(runs); out[("McNemar_sig_seeds", "")] = sig
        out.to_csv(f"{root}/multiseed_{tag}.csv")
        best = mean.max()
        lines = []
        for name in mean.index:
            cells = []
            for c in COLS:
                txt = f"{mean.loc[name, c]:.3f}$\\pm${std.loc[name, c]:.3f}"
                cells.append(f"\\textbf{{{txt}}}" if f"{mean.loc[name, c]:.3f}" == f"{best[c]:.3f}" else txt)
            label = name.replace(" (proposed)", "$^\\ast$")
            lines.append(f"{label} & " + " & ".join(cells) + f" & {sig[name]}/{len(runs)} \\\\")
        open(f"paper/tables/multiseed_{tag}.tex", "w").write("\n".join(lines) + "\n")
        print(f"== {tag} ({len(runs)} seeds)\n{mean[['Acc', 'MacroF1', 'MCC', 'AUC']].round(4).to_string()}\n")


def compact(root, models=("Vote-XLCL (proposed)", "XGB", "LGBM", "CB", "LR", "Stack-LDXR", "Persistence")):
    """One wide table: Acc and Macro-F1 (mean ± std over seeds) for key models in all 4 settings.
    A dagger marks models significantly different from the proposed one (McNemar p<0.05) in >= 3 seeds."""
    rows = {m: [] for m in models}
    for tag in TAGS:
        d = pd.read_csv(f"{root}/multiseed_{tag}.csv", header=[0, 1], index_col=0)
        sig = d[[c for c in d.columns if c[0] == "McNemar_sig_seeds"][0]]
        best = {c: d[("mean", c)].max() for c in ("Acc", "MacroF1")}
        for m in models:
            for c in ("Acc", "MacroF1"):
                mu, sd = d.loc[m, ("mean", c)], d.loc[m, ("std", c)]
                txt = f"{mu:.3f}$\\pm${sd:.3f}"
                if f"{mu:.3f}" == f"{best[c]:.3f}": txt = f"\\textbf{{{txt}}}"
                if c == "Acc" and sig[m] >= 3: txt += "$^\\dagger$"
                rows[m].append(txt)
    lines = [m.replace(" (proposed)", "$^\\ast$") + " & " + " & ".join(v) + " \\\\" for m, v in rows.items()]
    open("paper/tables/multiseed_compact.tex", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default="results")
    root = ap.parse_args().root
    aggregate(root); compact(root)
