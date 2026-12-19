# Project log and resume guide

Start here when you come back to this project. This file records what was done, why each decision was made, where every file is, and what is left.

Last updated: 2026-12-19

---

## 1. Project in one paragraph
This project predicts **tomorrow's** US-EPA AQI category for all **64 districts of Bangladesh**. It follows the process of the reference paper *"Towards Efficient and Scalable Ensemble ML Models for Lung Cancer Diagnosis"* (Paul et al., ECCE 2025): a binary and a multi-class task, imbalanced vs SMOTE training, 11+ baseline models and an ensemble. The method is made stricter than the reference paper so that the results hold up in peer review. The output is a 6-page IEEE draft in `paper/main.pdf`.

## 2. Resume in 5 minutes
```bash
cd AQIResearch                      # or: git clone https://github.com/pshawon/aqi-bd.git
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # also install pymupdf if you want to render PDF pages to images
python -m pytest -q test_pipeline.py          # 1 passed = no leakage
python aqi_pipeline.py --quick                # 3 min smoke test
python aqi_pipeline.py                        # full run, about 10-15 min on a MacBook Air M2 -> results/
python make_figures.py                        # figures/ + paper/tables/*.tex
cd paper && pdflatex main.tex && pdflatex main.tex   # -> paper/main.pdf
```
Tested with Python 3.9.6 on macOS (M2, 16 GB). Colab is **not** needed.

## 3. Key decisions and why (don't undo these without a reason)
| Decision | Why |
|---|---|
| Target = AQI on day **t+1**, features from day ≤ t | Same-day AQI is calculated from same-day PM2.5/PM10 (r = 0.92), so predicting it is leakage that gives fake 99% scores |
| **Chronological split**: train 2023–24, test 2025 | A random split leaks information through day-to-day autocorrelation |
| SMOTE on the **training set only** | The test set must keep its real class distribution |
| 5 classes: Very Unhealthy and Hazardous merged | Only 2 Hazardous days in the data |
| Proposed model = **Vote-XLCL** (soft vote of XGB, LGBM, CatBoost, LR) | It won on the **2024 validation year** (`select_ensemble.py`, output in `results_selection.txt`). It was never tuned on 2025 |
| Stack-LDXR from the reference paper kept as a baseline | Shows that the reference paper's design doesn't transfer to this domain, which is an honest and useful finding |
| SVM = LinearSVC + calibration | Kernel SVC is too slow on more than 50k rows (marked as a `shortcut:` comment in the code) |
| McNemar test + macro-F1 added | Reviewers distrust accuracy alone; these show whether the gains are significant and fair to rare classes |
| Fixed hyperparameters (no grid search) | Saves time; listed as a limitation in the paper |

## 4. Key numbers (test year 2025, n = 23,360 district-days)
| Setting | Vote-XLCL Acc | Macro-F1 | MCC | AUC | Significant vs LGBM? |
|---|---|---|---|---|---|
| Binary, imbalanced | 0.938 | 0.931 | 0.863 | 0.986 | No (p=0.42) |
| Binary, SMOTE | 0.938 | 0.931 | 0.864 | 0.986 | No (p=0.078) |
| Multi, imbalanced | 0.846 | 0.762 | 0.786 | 0.977 | **Yes (p=0.013)** |
| Multi, SMOTE | 0.841 | **0.798** | 0.781 | 0.977 | No (p=0.90) |

- SMOTE raises Very Unhealthy+ recall from **31.6% (86/272) to 63.2% (172/272)**.
- Stack-LDXR ranks 10th or lower by accuracy in every setting.
- The north-west (Rajshahi, Naogaon, Meherpur, Nawabganj) has AQI > 150 on 43–45% of days; the Chittagong Hill Tracts and Sunamganj on about 5%.
- SHAP top features: today's PM2.5, then PM10, then AQI, then wind, then rain.
- Train set: 46,336 samples. Features: 27. Unhealthy share of targets: 23.4% (2023) rising to 32.4% (2025), a distribution shift.

## 5. File map
| Path | What it is |
|---|---|
| `aqi_pipeline.py` | Main experiment: load, features, split, SMOTE, 14 models, metrics, McNemar, confusion matrices, ROC, SHAP |
| `select_ensemble.py` | Model selection: train 2023, validate 2024 (never touches 2025) |
| `test_pipeline.py` | Leakage tests (target = next day; train dates < test dates) |
| `make_figures.py` | Paper figures + LaTeX tables generated from the CSVs |
| `tune.py` | LGBM/XGB random search (2023 train → 2024 val, MCC) → `tuned_params.json`, `results/tuning_log.csv` |
| `aggregate_seeds.py` | `results/seed_*/` → `results/multiseed_*.csv` + `paper/tables/multiseed_*.tex` (mean ± std) |
| `colab_seeds.ipynb` | Colab notebook: tune → 5 seeds → aggregate → figures → zip download (resumable via Drive) |
| `results/` | `table_*.csv`, `cm_*.png`, `roc_*.png`, `shap_*.png`, `summary.json` (class counts, feature list) |
| `results_selection.txt` | 2024 validation scores used to choose Vote-XLCL |
| `run_log.txt` | Log of the full run |
| `figures/` | Fig. 1 pipeline, Fig. 2 Vote-XLCL, monthly AQI, district map, class distribution, model comparison |
| `paper/main.tex`, `paper/main.pdf` | 6-page IEEE draft; the tables are pulled in from `paper/tables/*.tex` |
| `Bangladesh_64Districts_weather_Data/` | Dataset (64 CSVs), CC BY 4.0, Karim 2026, DOI 10.17632/rd5cdx9shp.1 |
| `README.md` / `RESULTS.md` / `PAPER_GUIDE.md` | Overview, results summary, section-by-section writing guide |

## 6. Work log
1. Studied the reference paper's process (binary + multi-class, SMOTE, 11 models + Stacking LDXR, Acc/P/R/F1/FPR/MCC/κ).
2. Explored the data: 64 districts × 1,096 days, no missing values or duplicates. Found the same-day leakage problem.
3. Built a leakage-free pipeline and ran a quick test: the stacking models scored *worse* than single LightGBM.
4. Model selection on the 2024 validation year: soft voting (Vote-XLCL) was best, so it became the proposed model.
5. Full run on the M2 (about 10 min). Results are in Section 4 above. Pushed to GitHub (commit `5e94ce4`).
6. Verified references online. 7 related papers and the dataset DOI/license were confirmed; 4 Springer/PubMed pages were paywalled and are **not** cited.
7. Drew paper figures following the dataviz palette rules, and fixed layout problems after viewing every figure.
8. Wrote the 6-page LaTeX paper and checked every claim against the result CSVs (three wording fixes made). Fixed the SHAP axis label and regenerated only the SHAP plots (LGBM is deterministic, so the numbers are unchanged).
9. Added the dataset to the repo with attribution and pushed (commit `e74dd4e`).
10. Added `PROJECT_LOG.md` (commit `2e0392d`).
11. Added the persistence baseline (in every table, with McNemar), `--seed/--params/--out` options, `tune.py` (random search on 2023→2024, MCC), `aggregate_seeds.py` (mean ± std + count of seeds with significant McNemar) and `colab_seeds.ipynb`. All were smoke-tested with tiny settings; the full tuning and seed runs were **deliberately not run locally**, at the user's choice, and will run on Colab.

## 7. TODO (in priority order)
- [ ] **Author names and affiliations** in `paper/main.tex` (placeholders now).
- [ ] **Literature review:** read the 7 cited papers yourself and add 2–5 more (search terms are in `PAPER_GUIDE.md`). Cite only papers you have read.
- [ ] **Check the reference `dhakaaqi2026`** (marked `% TODO` in main.tex): find its authors and year on Zenodo (DOI 10.5281/zenodo.25134096).
- [ ] **Choose a venue** (ECCE, ICCIT, ICECTE, ICREST, STI…) and check its page limit and template.
- [ ] **Run `colab_seeds.ipynb` on Google Colab** (tuning + 5 seeds, about 3–4 h; the code is ready and smoke-tested). Then unzip the results into the repo and ask Claude to update the paper: Tables III–VI → tuned seed-96 run plus mean ± std tables, the Persistence row, Table II → tuned parameters, the abstract/results numbers, and this log.
- [x] Persistence baseline added (2026-12-19): binary Acc 0.895 / MF1 0.882 / MCC 0.764; multi Acc 0.742 / MF1 0.707 / MCC 0.643 (deterministic, no training). The current paper text does **not** include it yet.
- [ ] Optional: a real district map with a shapefile (the current map is a scatter plot of centroids).
- [ ] An AI-assistance disclosure, if the venue requires one.

## 8. Gotchas
- `select_ensemble.py` must be run from the repo root (it imports `aqi_pipeline`). Don't use `python -I`.
- LaTeX tables use `\csname @@input\endcsname` because a plain `\input` inside `tabular` breaks `\bottomrule`.
- Build with `pdflatex`. `tectonic` fails on the IEEE Times fonts.
- If you re-run `aqi_pipeline.py`, the numbers may shift slightly in the last decimal (multi-threaded boosting). If they change, re-run `make_figures.py` and update the numbers written in the text of `main.tex`, `RESULTS.md` and this file.
- Never change the model choice based on 2025 test scores. That would be data snooping.
