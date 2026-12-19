"""Leakage checks: python -m pytest test_pipeline.py"""
import numpy as np
from aqi_pipeline import load, make_features, split


def test_no_leakage():
    f, feats = make_features(load())
    # target must never be a feature, and no same-row future info
    assert not {"target_aqi", "y_multi", "y_bin", "target_date"} & set(feats)
    # target at day t equals the AQI recorded on day t+1 for the same district
    d = f[f.District == "Dhaka"].iloc[10]
    nxt = f[(f.District == "Dhaka") & (f.Date == d.target_date)].iloc[0]
    assert d.target_aqi == nxt.AQI_Level
    # chronological split: every train target precedes every test target
    tr = f.target_date.dt.year < 2025
    assert f.loc[tr, "target_date"].max() < f.loc[~tr, "target_date"].min()
    Xtr, Xte, ytr, yte = split(f, feats, "y_multi")
    assert len(Xtr) + len(Xte) == len(f) and set(np.unique(ytr)) == set(range(5))


def test_persistence_baseline():
    from aqi_pipeline import persistence
    f, feats = make_features(load())
    te = f.target_date.dt.year >= 2025
    p = persistence(f, "binary")
    assert len(p) == te.sum() and set(np.unique(p)) <= {0, 1}
    assert (p == (f.loc[te, "AQI_Level"] > 150).values).all()
    assert set(np.unique(persistence(f, "multi"))) <= set(range(5))
