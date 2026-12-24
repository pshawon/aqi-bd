# Results (final: tuned LGBM/XGB, 5 seeds, run on Google Colab)

The test set is all of 2025: 64 districts, 23,360 district-days. The proposed model is **Vote-XLCL** (soft voting of XGB, LightGBM, CatBoost and LR); its design was fixed on the 2024 validation year *before* tuning.
Seeds: 96 (main run, `results/table_*.csv`), 7, 42, 123 and 2025 (`results/seed_*/`). Mean ± std over seeds is in `results/multiseed_*.csv`. Tuned settings are in `tuned_params.json`.

## Mean ± std over 5 seeds (accuracy / macro-F1)
| Setting | Vote-XLCL | Tuned XGB | Tuned LGBM | Persistence (tomorrow = today) |
|---|---|---|---|---|
| Binary, imbalanced | **0.939±0.000** / **0.932** | 0.937 / 0.929 | 0.938 / 0.931 | 0.895 / 0.882 |
| Binary, SMOTE | **0.937±0.001** / **0.931** | 0.936 / 0.930 | **0.937** / **0.931** | 0.895 / 0.882 |
| Multi, imbalanced | 0.844±0.001 / 0.768 | **0.845** / 0.769 | 0.840 / 0.718 | 0.742 / 0.707 |
| Multi, SMOTE | 0.833±0.001 / **0.798** | **0.835** / 0.797 | 0.830 / 0.792 | 0.742 / 0.707 |

## What to say in the paper (honestly)
- Vote-XLCL is the **only model in the top 2 of all 20 runs** (4 settings × 5 seeds). It ranks first in 9 of them and has the **highest mean AUC in every setting** (0.976–0.986).
- **Tuned XGBoost matches it on the 5-class task**: it is ahead by 0.1–0.2 points, but significantly better in only 2 of the 10 five-class runs (both with SMOTE). The ensemble was *not* re-selected after seeing 2025, to avoid data snooping.
- The **persistence baseline** is beaten by +4.4 points (binary) and +10.2 points (5-class).
- **Stack-LDXR** from the reference paper ranks 10th or lower of 15 in every setting.
- **SMOTE** (seed 96, 5-class) raises Very Unhealthy+ recall from **29.8% (81/272) to 81.3% (221/272)**. The cost is more false alarms (Unhealthy predicted as Very Unhealthy+ rises from 22 to 141).
- **SHAP:** today's PM2.5 dominates both tasks. Five-class: then PM10, today's AQI, rainfall, 3/7-day PM2.5 means. Binary: then today's AQI, rainfall, PM10, wind.
- **Without SMOTE, Vote-XLCL finds fewer Very Unhealthy+ days than persistence** (29.8% vs 61.8%); with SMOTE it finds 81.3%.
- **Data caveats:** the PM2.5/PM10 ratio jumps from about 0.70 to 0.96 on 12-13 Nov 2024 (CAMS cycle 49R1), so don't claim that 2025 air got worse; the 64 districts have only 55 distinct pollution series, so McNemar p-values are optimistic; dataset PM2.5 is well below ground measurements.
- Run variation is small (accuracy std ≤ 0.003 for Vote-XLCL, XGB and LGBM).

## Environment (Colab)
See `results/colab_versions.txt` (scikit-learn 1.6.1, XGBoost 3.4.1, LightGBM 4.6.0, CatBoost 1.2.10).
