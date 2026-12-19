"""Model selection on a validation year: train 2023 -> validate 2024. The 2025 test set is not used."""
import warnings; warnings.filterwarnings("ignore")
import pandas as pd
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from aqi_pipeline import load, make_features, models, metrics

f, feats = make_features(load())
print(pd.crosstab(f.target_date.dt.year, f.y_multi, normalize="index").round(3))
for ycol, n in (("y_multi", 5), ("y_bin", 2)):
    tr, va = f.target_date.dt.year == 2023, f.target_date.dt.year == 2024
    sc = StandardScaler().fit(f.loc[tr, feats])
    Xtr, Xva = sc.transform(f.loc[tr, feats]), sc.transform(f.loc[va, feats])
    ytr, yva = f.loc[tr, ycol].values, f.loc[va, ycol].values
    M = models(n)
    base = [("xgb", M["XGB"]), ("lgbm", M["LGBM"]), ("cat", M["CB"]), ("lr", M["LR"])]
    cand = {k: M[k] for k in ("LGBM", "XGB", "CB", "LR", "Stack-LDXR")}
    cand["Stack-XLCL (LR meta)"] = StackingClassifier(base, final_estimator=LogisticRegression(max_iter=2000), cv=5)
    cand["Vote-XLC"] = VotingClassifier(base[:3], voting="soft")
    cand["Vote-XLCL"] = VotingClassifier(base, voting="soft")
    for k, m in cand.items():
        m.fit(Xtr, ytr); p = m.predict_proba(Xva); r = metrics(yva, p.argmax(1), p, n)
        print(ycol, f"{k:22s}", {a: round(float(r[a]), 4) for a in ("Acc", "MacroF1", "MCC", "AUC")}, flush=True)
