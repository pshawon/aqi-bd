"""Random-search tuning of LightGBM and XGBoost on 2023 (train) -> 2024 (validation).
The 2025 test year is never used. Writes tuned_params.json for aqi_pipeline.py --params.

Usage: python tune.py [--iters 30]
"""
import argparse, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import ParameterSampler
from sklearn.metrics import matthews_corrcoef
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from aqi_pipeline import load, make_features, SEED

SPACE = {
    "LGBM": {"n_estimators": randint(100, 801), "learning_rate": loguniform(0.01, 0.2),
             "num_leaves": randint(15, 128), "min_child_samples": randint(10, 101),
             "subsample": uniform(0.6, 0.4), "subsample_freq": [1], "colsample_bytree": uniform(0.6, 0.4),
             "reg_lambda": loguniform(1e-3, 10)},
    "XGB": {"n_estimators": randint(100, 801), "learning_rate": loguniform(0.01, 0.2),
            "max_depth": randint(3, 11), "min_child_weight": randint(1, 11),
            "subsample": uniform(0.6, 0.4), "colsample_bytree": uniform(0.6, 0.4),
            "reg_lambda": loguniform(1e-3, 10)},
}
BUILD = {"LGBM": lambda p: LGBMClassifier(**p, random_state=SEED, n_jobs=-1, verbose=-1),
         "XGB": lambda p: XGBClassifier(**p, random_state=SEED, n_jobs=-1, verbosity=0, eval_metric="logloss")}


def to_py(p):  # numpy scalars -> plain JSON types
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in p.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--out", default="tuned_params.json"); a = ap.parse_args()
    f, feats = make_features(load())
    tr, va = f.target_date.dt.year == 2023, f.target_date.dt.year == 2024
    sc = StandardScaler().fit(f.loc[tr, feats])
    Xtr, Xva = sc.transform(f.loc[tr, feats]), sc.transform(f.loc[va, feats])
    best, log = {}, []
    for task, ycol in (("binary", "y_bin"), ("multi", "y_multi")):
        ytr, yva = f.loc[tr, ycol].values, f.loc[va, ycol].values
        best[task] = {}
        for name, space in SPACE.items():
            top = (-1, None)
            for i, p in enumerate(ParameterSampler(space, a.iters, random_state=SEED)):
                t = time.time(); m = BUILD[name](p).fit(Xtr, ytr)
                mcc = matthews_corrcoef(yva, m.predict(Xva))  # MCC: balanced single number
                log.append({"task": task, "model": name, "iter": i, "val_MCC": round(mcc, 4), **to_py(p)})
                if mcc > top[0]: top = (mcc, to_py(p))
                print(f"[{task}] {name} {i + 1}/{a.iters} MCC={mcc:.4f} best={top[0]:.4f} ({time.time() - t:.0f}s)", flush=True)
            best[task][name] = top[1]
            best[task][f"_{name}_val_MCC"] = round(top[0], 4)
    # aqi_pipeline ignores keys starting with "_" (kept for the paper's record)
    json.dump(best, open(a.out, "w"), indent=1)
    import pandas as pd; pd.DataFrame(log).to_csv("results/tuning_log.csv", index=False)
    print(json.dumps(best, indent=1))


if __name__ == "__main__":
    main()
