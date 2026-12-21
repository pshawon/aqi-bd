# Next-Day Air-Quality Category Prediction for 64 Districts of Bangladesh with Ensemble Machine Learning

> **Coming back to this project? Start with [`RESUME.md`](RESUME.md).**

This repository follows the same process as *"Towards Efficient and Scalable Ensemble Machine Learning Models for Lung Cancer Diagnosis"* (Paul et al., ECCE 2025), applied to air quality. The method has also been made stricter in the places where the reference paper could overstate its results.

## Dataset

**Bangladesh 64 Districts Daily Climate and AQI** (published April 2026). It has daily data for all 64 districts from 2023-01-01 to 2025-12-31: 70,144 rows, with no missing values and no duplicates.
Columns: `Date, District, Latitude, Longitude, Avg_Temperature_C, Rainfall_mm, Max_Wind_Speed_kmh, PM10, PM2.5, AQI_Level`

The 64 CSV files are in `Bangladesh_64Districts_weather_Data/`. They are redistributed unchanged under the dataset's **CC BY 4.0** license.
**Source:** R. Karim, "Bangladesh 64 Districts Daily Climate and Air Quality (AQI) Dataset (2023–2025)", Mendeley Data, V1, 2026, doi:[10.17632/rd5cdx9shp.1](https://doi.org/10.17632/rd5cdx9shp.1). The data was derived from the Open-Meteo API. Please cite the original dataset if you use it.

## Task (two scales, as in the reference paper)

| Task | Target (AQI of the **next** day) | Classes |
|---|---|---|
| Binary | US AQI > 150 (Unhealthy) vs ≤ 150 | 2 |
| Multi-class | US EPA categories: Good / Moderate / USG / Unhealthy / Very Unhealthy+ | 5 (Very Unhealthy and Hazardous are merged because there are only 2 Hazardous days) |

**Why next-day:** same-day AQI is calculated from that day's PM2.5 and PM10 (r = 0.92). Predicting it would be target leakage that gives meaningless 99%+ scores. All features use only data available on day *t*.

## Process (mapped to the reference paper)

| Reference paper (lung cancer) | This work (AQI) |
|---|---|
| Label encoding, duplicate removal | Category binning, duplicate check, per-district lag and rolling features (PM2.5, PM10 and AQI at lags 1–2 with 3- and 7-day means; weather; season sin/cos; lat/lon) |
| Random 80/20 split | **Chronological split**: train on 2023–2024, test on 2025. A random split leaks information through day-to-day autocorrelation. |
| SMOTE (on the whole dataset) | SMOTE **on the training set only**; the test set keeps its real distribution |
| 11 ML models | DT, RF, GBC, LR, KNN, MLP, ADB, GNB, CatBoost, XGB, SVM, plus LightGBM |
| Proposed Stacking LDXR | Stacking LDXR is **replicated as a baseline**. The proposed model is **Vote-XLCL** (soft voting of XGB, LightGBM, CatBoost and LR), chosen on a 2024 validation year (`select_ensemble.py`) and never on the test set |
| Acc, P, R, F1, FPR, MCC, Kappa | The same metrics, plus **macro-F1** (fair to rare classes), ROC-AUC and a **McNemar test** of significance against each model |
| Confusion matrix, ROC curves | The same, plus **SHAP** feature importance (the reference paper's stated future work) |

## Run (a MacBook Air M2 is enough: the full run takes about 10–15 minutes, so Colab is not needed)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q test_pipeline.py      # leakage checks
python select_ensemble.py                 # model selection on the 2024 validation year
python aqi_pipeline.py                    # full experiment -> results/
python aqi_pipeline.py --quick            # 3-minute smoke run
python make_figures.py                    # paper figures -> figures/, LaTeX tables -> paper/tables/
cd paper && pdflatex main.tex && pdflatex main.tex   # builds paper/main.pdf
```

### Tuning + 5 seeds on Google Colab (recommended for the heavy runs)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pshawon/aqi-bd/blob/main/colab_seeds.ipynb)

`colab_seeds.ipynb` runs `tune.py` (LightGBM/XGB random search, 2023→2024 only), then `aqi_pipeline.py` with 5 seeds (96, 7, 42, 123, 2025) using the tuned settings, then `aggregate_seeds.py` (mean ± std tables) and `make_figures.py`. Results are saved in Google Drive, so the notebook can resume after a disconnect. Expect roughly 3–4 hours on free Colab.

Command-line options: `aqi_pipeline.py --seed N --params tuned_params.json --out results/seed_N`. Every table includes a **Persistence** baseline (tomorrow's category = today's).

Outputs in `results/`: `table_{binary,multi}_{imbalanced,smote}.csv` (Tables III–VI style), `cm_*.png`, `roc_*.png`, `shap_*_smote.png` and `summary.json` (class counts and the feature list).

## Results

See `RESULTS.md`, which is generated from `results/`.

> **Coming back to this project? Start with [`PROJECT_LOG.md`](PROJECT_LOG.md)**: decisions, file map, key numbers and TODO.

## Paper

- **Thesis (long version, 46 pages, 7 chapters):** [`paper/thesis.pdf`](paper/thesis.pdf), built from `paper/thesis.tex`. Extra figures come from `python thesis_figures.py` and are saved in `figures/thesis/`.
- **Draft:** [`paper/main.pdf`](paper/main.pdf), built from `paper/main.tex` (IEEE conference template, 6 pages). The tables are generated automatically from `results/`.
- **Figures:** in `figures/`: pipeline (Fig. 1), Vote-XLCL block diagram, monthly seasonality, district map, class distribution and model comparison. Confusion matrices, ROC curves and SHAP plots are in `results/`.
- **Writing guide and checklist:** `PAPER_GUIDE.md`.
