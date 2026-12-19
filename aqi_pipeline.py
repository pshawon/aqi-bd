"""Next-day AQI category prediction for 64 Bangladesh districts.

Mirrors the process of "Towards Efficient and Scalable Ensemble ML Models for
Lung Cancer Diagnosis" (ECCE 2025): binary + multi-class task, imbalanced vs
SMOTE-balanced, 11 baselines + stacking ensembles, Acc/P/R/F1/FPR/MCC/Kappa,
confusion matrices, ROC curves. Adds: leakage-free features, chronological
split, SMOTE on train only, macro-F1, SHAP.

Usage:  python aqi_pipeline.py [--quick]
"""
import argparse, glob, json, os, time
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                              AdaBoostClassifier, StackingClassifier,
                              VotingClassifier)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             matthews_corrcoef, cohen_kappa_score, confusion_matrix,
                             roc_auc_score, roc_curve, ConfusionMatrixDisplay)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from scipy.stats import binomtest

SEED = 96
DATA_DIR = "Bangladesh_64Districts_weather_Data"
OUT = "results"
# US EPA AQI breakpoints; Very Unhealthy and Hazardous merged (2 Hazardous days in data)
MULTI_BINS = [-np.inf, 50, 100, 150, 200, np.inf]
MULTI_LABELS = ["Good", "Moderate", "USG", "Unhealthy", "VeryUnhealthy+"]
BIN_LABELS = ["Acceptable(<=150)", "Unhealthy(>150)"]
PROPOSED = "Vote-XLCL (proposed)"


def load(data_dir=DATA_DIR):
    df = pd.concat(pd.read_csv(f) for f in sorted(glob.glob(f"{data_dir}/*.csv")))
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.drop_duplicates().sort_values(["District", "Date"]).reset_index(drop=True)
    return df


def make_features(df):
    """Features use only information available at day t; target is AQI at day t+1."""
    g = df.groupby("District", group_keys=False)
    f = df.copy()
    for col in ["PM2.5", "PM10", "AQI_Level"]:
        for lag in (1, 2):
            f[f"{col}_lag{lag}"] = g[col].shift(lag)
        f[f"{col}_roll3"] = g[col].transform(lambda s: s.rolling(3).mean())
        f[f"{col}_roll7"] = g[col].transform(lambda s: s.rolling(7).mean())
    for col in ["Avg_Temperature_C", "Rainfall_mm", "Max_Wind_Speed_kmh"]:
        f[f"{col}_lag1"] = g[col].shift(1)
    f["Rain_roll3"] = g["Rainfall_mm"].transform(lambda s: s.rolling(3).sum())
    m = f["Date"].dt.month
    f["month_sin"], f["month_cos"] = np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)
    f["dow"] = f["Date"].dt.dayofweek
    f["target_aqi"] = g["AQI_Level"].shift(-1)
    f["target_date"] = g["Date"].shift(-1)
    f = f.dropna().reset_index(drop=True)
    f["y_multi"] = pd.cut(f["target_aqi"], MULTI_BINS, labels=False).astype(int)
    f["y_bin"] = (f["target_aqi"] > 150).astype(int)
    feats = [c for c in f.columns if c not in
             ("Date", "District", "target_aqi", "target_date", "y_multi", "y_bin")]
    return f, feats


def split(f, feats, ycol, test_year=2025):
    """Chronological split: train on 2023-2024, test on 2025 (no look-ahead)."""
    tr = f["target_date"].dt.year < test_year
    return f.loc[tr, feats].values, f.loc[~tr, feats].values, f.loc[tr, ycol].values, f.loc[~tr, ycol].values


def models(n_classes, quick=False, params=None):
    """params: optional {"XGB": {...}, "LGBM": {...}} from tune.py; also used inside the ensembles."""
    n_est = 50 if quick else 200
    p = params or {}
    xgb = lambda: XGBClassifier(**{"n_estimators": n_est, "max_depth": 6, "learning_rate": 0.1, **p.get("XGB", {}),
                                   "random_state": SEED, "eval_metric": "logloss", "n_jobs": -1, "verbosity": 0})
    lgbm = lambda: LGBMClassifier(**{"n_estimators": n_est, "learning_rate": 0.05, "num_leaves": 31, **p.get("LGBM", {}),
                                     "random_state": SEED, "n_jobs": -1, "verbose": -1})
    cat = lambda: CatBoostClassifier(iterations=n_est, depth=6, random_state=SEED, verbose=0,
                                     thread_count=-1)
    rf = lambda: RandomForestClassifier(n_estimators=n_est // 2, random_state=SEED, n_jobs=-1)
    lr = lambda: LogisticRegression(C=1.0, max_iter=2000)
    dt = lambda: DecisionTreeClassifier(max_depth=8, random_state=SEED)
    return {
        "DT": dt(),
        "RF": rf(),
        "GBC": GradientBoostingClassifier(n_estimators=n_est // 2, max_depth=3,
                                          max_features="log2", random_state=42),
        "LR": lr(),
        "KNN": KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=-1),
        "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True,
                             max_iter=300, random_state=SEED),
        "ADB": AdaBoostClassifier(random_state=SEED),
        "GNB": GaussianNB(),
        "CB": cat(),
        "XGB": xgb(),
        # shortcut: linear SVM via LinearSVC+calibration; kernel SVC is O(n^2) on 50k+ rows
        "SVM": CalibratedClassifierCV(LinearSVC(C=1.0, max_iter=5000), cv=3),
        "LGBM": lgbm(),
        # replication of the reference paper's Stacking LDXR (LR, DT, XGB, RF -> RF meta)
        "Stack-LDXR": StackingClassifier(
            [("lr", lr()), ("dt", dt()), ("xgb", xgb()), ("rf", rf())],
            final_estimator=RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
            cv=5, n_jobs=1),
        # proposed: soft voting over boosting family + linear model; chosen on 2024
        # validation year (select_ensemble.py), never on the 2025 test set
        PROPOSED: VotingClassifier(
            [("xgb", xgb()), ("lgbm", lgbm()), ("cat", cat()), ("lr", lr())], voting="soft"),
    }


def metrics(y, pred, proba, n_classes):
    cm = confusion_matrix(y, pred, labels=range(n_classes))
    fp = cm.sum(0) - np.diag(cm); tn = cm.sum() - cm.sum(0) - cm.sum(1) + np.diag(cm)
    fpr = np.mean(fp / np.maximum(fp + tn, 1))
    spec = 1 - fpr
    auc = (roc_auc_score(y, proba[:, 1]) if n_classes == 2 else
           roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=range(n_classes)))
    return dict(Acc=accuracy_score(y, pred),
                P=precision_score(y, pred, average="weighted", zero_division=0),
                R=recall_score(y, pred, average="weighted", zero_division=0),
                F1=f1_score(y, pred, average="weighted", zero_division=0),
                MacroF1=f1_score(y, pred, average="macro", zero_division=0),
                Spec=spec, FPR=fpr, MCC=matthews_corrcoef(y, pred),
                CK=cohen_kappa_score(y, pred), AUC=auc)


def plot_roc(curves, n_classes, path, title):
    plt.figure(figsize=(6, 5))
    for name, (y, proba) in curves.items():
        if n_classes == 2:
            fpr, tpr, _ = roc_curve(y, proba[:, 1])
        else:  # micro-average one-vs-rest
            fpr, tpr, _ = roc_curve(label_binarize(y, classes=range(n_classes)).ravel(), proba.ravel())
        plt.plot(fpr, tpr, lw=1.2, label=name)
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.title(title)
    plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()


def persistence(f, task, test_year=2025):
    """Naive baseline: tomorrow's category = today's category (no training)."""
    today = f.loc[f["target_date"].dt.year >= test_year, "AQI_Level"]
    return (today > 150).astype(int).values if task == "binary" else pd.cut(today, MULTI_BINS, labels=False).astype(int).values


def run(task, f, feats, balanced, quick, params=None):
    ycol, labels = ("y_bin", BIN_LABELS) if task == "binary" else ("y_multi", MULTI_LABELS)
    n = len(labels)
    Xtr, Xte, ytr, yte = split(f, feats, ycol)
    sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    if balanced:  # SMOTE on the training fold only; test set keeps the real distribution
        Xtr, ytr = SMOTE(random_state=SEED).fit_resample(Xtr, ytr)
    tag = f"{task}_{'smote' if balanced else 'imbalanced'}"
    rows, curves, fitted = {}, {}, {}
    for name, m in models(n, quick, params).items():
        t = time.time(); m.fit(Xtr, ytr); fit_s = time.time() - t
        proba = m.predict_proba(Xte); pred = proba.argmax(1)
        rows[name] = {**metrics(yte, pred, proba, n), "FitSec": fit_s}
        curves[name] = (yte, proba); fitted[name] = m
        print(f"  [{tag}] {name:24s} Acc={rows[name]['Acc']:.3f} MacroF1={rows[name]['MacroF1']:.3f} ({fit_s:.0f}s)", flush=True)
    pred = persistence(f, task); proba = np.eye(n)[pred]  # one-hot "probabilities"
    rows["Persistence"] = {**metrics(yte, pred, proba, n), "FitSec": 0.0}; curves["Persistence"] = (yte, proba)
    res = pd.DataFrame(rows).T.round(4)
    # McNemar exact test: proposed vs every other model (are the error sets different?)
    ok = curves[PROPOSED][1].argmax(1) == yte
    for name, (_, pr) in curves.items():
        o = pr.argmax(1) == yte; b, c = int((ok & ~o).sum()), int((~ok & o).sum())
        res.loc[name, "McNemar_p"] = binomtest(b, b + c).pvalue if b + c else 1.0
    res.to_csv(f"{OUT}/table_{tag}.csv")
    best = PROPOSED
    ConfusionMatrixDisplay(confusion_matrix(yte, curves[best][1].argmax(1), labels=range(n)),
                           display_labels=labels).plot(cmap="Blues", xticks_rotation=30, colorbar=False)
    plt.title(f"{best}: {tag}"); plt.tight_layout(); plt.savefig(f"{OUT}/cm_{tag}.png", dpi=200); plt.close()
    plot_roc(curves, n, f"{OUT}/roc_{tag}.png", f"ROC: {tag}")
    counts = dict(train=np.bincount(ytr, minlength=n).tolist(), test=np.bincount(yte, minlength=n).tolist())
    return res, fitted, counts, (Xtr, Xte)


def shap_plot(model, Xte, feats, tag):
    import shap
    lgbm = model.named_estimators_["lgbm"]
    sample = Xte[np.random.default_rng(SEED).choice(len(Xte), min(2000, len(Xte)), replace=False)]
    sv = shap.TreeExplainer(lgbm).shap_values(sample)
    if isinstance(sv, list): sv = np.abs(np.stack(sv)).mean(0)   # multi-class: mean |SHAP| over classes
    elif sv.ndim == 3: sv = np.abs(sv).mean(2)
    shap.summary_plot(sv, sample, feature_names=feats, show=False, plot_type="bar", max_display=15)
    plt.xlabel("mean |SHAP value|"); plt.tight_layout(); plt.savefig(f"{OUT}/shap_{tag}.png", dpi=200); plt.close()


def main():
    global SEED, OUT
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--data", default=DATA_DIR)
    ap.add_argument("--seed", type=int, default=SEED, help="seed for SMOTE and all models")
    ap.add_argument("--params", help="tuned_params.json from tune.py")
    ap.add_argument("--out", default=OUT, help="output folder"); a = ap.parse_args()
    SEED, OUT = a.seed, a.out
    params = json.load(open(a.params)) if a.params else {}
    os.makedirs(OUT, exist_ok=True)
    f, feats = make_features(load(a.data))
    print(f"rows={len(f)} features={len(feats)}")
    summary = {"features": feats, "class_counts": {}, "seed": SEED, "params": params}
    for task in ("binary", "multi"):
        for balanced in (False, True):
            res, fitted, counts, (_, Xte) = run(task, f, feats, balanced, a.quick, params.get(task))
            tag = f"{task}_{'smote' if balanced else 'imbalanced'}"
            summary["class_counts"][tag] = counts
            if balanced: shap_plot(fitted[PROPOSED], Xte, feats, tag)
            print(res[["Acc", "F1", "MacroF1", "MCC", "CK", "AUC"]].to_string(), "\n")
    json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
