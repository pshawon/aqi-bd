# Results (test set = all of 2025, 64 districts, 23,296 district-days)

The proposed model is **Vote-XLCL** (soft voting of XGB, LightGBM, CatBoost and LR). Full tables are in `results/table_*.csv`.

| Setting | Acc | Weighted F1 | Macro-F1 | MCC | κ | AUC | Best single model (Acc) | McNemar p vs it |
|---|---|---|---|---|---|---|---|---|
| Binary, imbalanced | **0.938** | 0.939 | 0.931 | 0.863 | 0.863 | 0.986 | LGBM 0.938 | 0.42 (n.s.) |
| Binary, SMOTE | **0.938** | 0.938 | 0.931 | 0.864 | 0.863 | 0.986 | LGBM 0.936 | 0.078 (n.s.) |
| Multi-class, imbalanced | **0.846** | 0.843 | 0.762 | 0.786 | 0.786 | 0.977 | XGB 0.843 | 0.020 |
| Multi-class, SMOTE | 0.841 | 0.840 | **0.798** | 0.781 | 0.781 | 0.977 | LGBM 0.841 | 0.90 (n.s.) |

Points to make in the paper:
- Vote-XLCL ranks first or tied for first in every setting and has the highest AUC everywhere. It is **significantly** better (p < 0.05) than 11 of the 13 other models in every setting. In 3 of the 4 settings, however, it is **not** significantly better than LightGBM. Report this honestly.
- The Stacking LDXR from the reference paper does **not** transfer: it ranks below most single models (for example, binary SMOTE Acc 0.867).
- SMOTE has little effect on accuracy, but it raises multi-class macro-F1 from 0.762 to **0.798**. This improves recall for the rare *Very Unhealthy+* class, which matters most for public-health warnings.
- All errors fall between neighbouring categories (see `results/cm_multi_smote.png`).
- SHAP: today's PM2.5 and PM10 dominate, followed by today's AQI, wind speed and rainfall. These effects make physical sense.
- Model selection was done on 2024 only (`results_selection.txt`).
