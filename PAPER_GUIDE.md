# Paper guide: section by section

> **Status:** full drafts exist: conference paper `paper/main.pdf` (6 pages) and thesis `paper/thesis.pdf` (87 pages). Reference checklist: `docs/REFERENCES.md`. Before submitting, you still need to: (1) add real author names and affiliations; (2) read the 7 related-work papers yourself and expand Section II to 8–12 papers; (3) check the reference marked `TODO` (authors of the Dhaka-AQI-Forecasting code); (4) adjust the template to the target venue.

Working title: **"Leakage-Free Ensemble Learning for Next-Day Air Quality Category Prediction Across 64 Districts of Bangladesh"**

Use the same IEEE conference template (two columns, 5–6 pages) as the reference paper.

## Suitable venues (check the current year's deadlines)
- Bangladesh IEEE conferences: ECCE (CUET), ICCIT, ICECTE (RUET), ICREST, STI, QPAIN, ICAEEE. These are the same tier as the reference paper.
- Journals, for an extended version: *Heliyon*, *Results in Engineering*, *Environmental Challenges*, *Atmospheric Pollution Research*, *Array*.

## I. Introduction (about 0.75 page)
1. Problem: Bangladesh ranks among the most polluted countries, and PM2.5 drives respiratory and cardiovascular disease. Cite WHO and IQAir (look up the current figures; don't copy numbers from this guide).
2. Gap: most Bangladeshi AQI studies (a) cover only Dhaka or a few stations, (b) predict *same-day* AQI from same-day PM, which is circular, or (c) use random splits on time series, which inflates scores.
3. Contributions (3 bullets, written the same way as the reference paper):
   - A leakage-free next-day AQI category framework over **all 64 districts** (2023–2025).
   - An evaluation of 12 ML models plus 2 ensembles on **two scales** (binary and 5-class), before and after SMOTE, with chronological testing.
   - A soft-voting ensemble (Vote-XLCL), SHAP explanations and McNemar significance tests. Also report honestly where ensembling does **not** help (for example, Stack-LDXR transferred from the reference paper).

## II. Literature review (about 0.75 page, 8–12 papers)
Search Google Scholar and IEEE Xplore for:
- "air quality index prediction Bangladesh machine learning"
- "Dhaka PM2.5 forecasting"
- "AQI classification XGBoost / LightGBM / ensemble"
- "SMOTE air quality classification"
- "SHAP air pollution prediction"

For each paper, note its dataset, region, models, best score, **split type (random or temporal)** and **whether same-day PM was used as an input**. That last column is your gap argument. Finish with a summary table. Cite only papers you have actually opened, and check every reference.

## III. Methodology
A. Approach overview: Fig. 1 is the pipeline diagram (data → features → chronological split → SMOTE (train only) → 14 models → metrics, McNemar and SHAP).
B. Dataset description: Table I gives the class counts for the train and test sets, imbalanced and after SMOTE (from `results/summary.json`). Add a map of the 64 districts and a monthly AQI seasonality plot; the winter peak in Dec–Feb is a strong figure.
C. Preprocessing: target construction (US EPA breakpoints), lag and rolling features, standardisation (fit on the training set only), SMOTE (training set only). **State explicitly why same-day PM2.5 is excluded as a direct predictor of the same-day label.**
D. ML algorithms: short descriptions, as in the reference paper. Keep these brief; reviewers skim them.
E. Proposed Vote-XLCL: a block diagram showing XGB, LGBM, CatBoost and LR → averaged probabilities → argmax. Explain that it was selected on the 2024 validation year (`results_selection.txt`).
F. Metrics: Acc, P, R, F1 (weighted), macro-F1, specificity, FPR, MCC, Cohen's κ, ROC-AUC and the McNemar test.

## IV. Results and discussion
- Table II: hyperparameters (copy them from `models()` in `aqi_pipeline.py`).
- Tables III–VI: `results/table_*.csv` (binary and multi-class, imbalanced and SMOTE).
- Fig. 3: confusion matrices (`results/cm_*.png`). Fig. 4: ROC curves (`results/roc_*.png`). Fig. 5: SHAP (`results/shap_*.png`).
- Discussion points:
  1. Which classes are confused? These are usually neighbouring categories (USG and Unhealthy).
  2. Did SMOTE help? Report it honestly. On temporal data, SMOTE often helps macro-F1 and the rare *Very Unhealthy+* class while hurting accuracy.
  3. SHAP: lagged AQI and PM dominate, and the seasonal and wind or rain effects make physical sense.
  4. Is the proposed model *significantly* better? Use the McNemar p-values. If a difference is not significant, say so.
  5. Distribution shift: 2025 has more Unhealthy days than 2023 (see `results_selection.txt`).

## V. Conclusion and future work
Summarise the gains and their limits. Future work: spatial models (GNN across districts), multi-day horizons, satellite AOD inputs, and deep sequence models (LSTM/TFT).

## Honesty checklist (reviewers look for these)
- [x] No test-set tuning: model selection uses only `select_ensemble.py` on 2024.
- [x] SMOTE applied only to the training data.
- [x] Results are reported exactly as produced, including cases where the proposed model does not win.
- [ ] The dataset is cited with its DOI, and the code link (this repository) is included in the paper.
- [ ] Any AI-assistance disclosure follows the venue's policy.
