# Project log and resume guide

> **Quick start → [`RESUME.md`](RESUME.md).** This file is the detailed history.

Start here when you come back to this project. This file records what was done, why each decision was made, where every file is, and what is left.

Last updated: 2026-12-24

---

## 1. Project in one paragraph
This project predicts **tomorrow's** US-EPA AQI category for all **64 districts of Bangladesh**. It follows the process of the reference paper *"Towards Efficient and Scalable Ensemble ML Models for Lung Cancer Diagnosis"* (Paul et al., ECCE 2025): a binary and a multi-class task, imbalanced vs SMOTE training, 11+ baseline models and an ensemble. The method is made stricter than the reference paper so that the results hold up in peer review. The outputs are a 6-page IEEE draft (`paper/main.pdf`) and an 89-page thesis version (`paper/thesis.pdf`).

## 2. Resume in 5 minutes
```bash
cd AQIResearch                      # or: git clone https://github.com/pshawon/aqi-bd.git
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # also install pymupdf if you want to render PDF pages to images
python -m pytest -q test_pipeline.py          # 2 passed = no leakage + baseline OK
python aqi_pipeline.py --quick                # 3 min smoke test
# Full runs / tuning / seeds: use colab_seeds.ipynb on Colab (do NOT run heavy jobs locally)
python make_figures.py                        # figures/ + paper/tables/*.tex
python thesis_figures.py                      # figures/thesis/ (plots only)
cd paper && pdflatex main.tex && pdflatex main.tex   # -> paper/main.pdf
pdflatex thesis.tex && pdflatex thesis.tex && pdflatex thesis.tex   # -> paper/thesis.pdf
```
Tested with Python 3.9.6 on macOS (M2, 16 GB). The final numbers come from Colab (see Gotchas).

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
| Only LGBM/XGB tuned (random search, 30 iter, 2023→2024 MCC) | They drive both ensembles; other models keep standard settings (listed as a limitation) |
| Vote-XLCL not re-selected after tuning | Re-selecting after seeing 2025 would be snooping |

## 4. Key numbers (FINAL: tuned LGBM/XGB, 5 seeds on Colab; test year 2025, n = 23,360)
Mean ± std accuracy over seeds 96, 7, 42, 123 and 2025. Full tables are in `RESULTS.md` and `results/multiseed_*.csv`.

| Setting | Vote-XLCL | Tuned XGB | Tuned LGBM | Persistence |
|---|---|---|---|---|
| Binary, imbalanced | **0.939±0.000** | 0.937 | 0.938 | 0.895 |
| Binary, SMOTE | **0.937±0.001** | 0.936 | 0.937 | 0.895 |
| Multi, imbalanced | 0.844±0.001 | **0.845** | 0.840 | 0.742 |
| Multi, SMOTE | 0.833±0.001 (best macro-F1 0.798) | **0.835** | 0.830 | 0.742 |

- **Headline (honest):** Vote-XLCL is the only model in the top 2 of all 20 runs, has the best AUC everywhere, and beats persistence by 4.4/10.2 points. Tuned XGB ties it on the 5-class task (significant in only 2/10 runs).
- SMOTE (seed 96): Very Unhealthy+ recall rises from 29.8% to 81.3%.
- Stack-LDXR ranks 10th or lower of 15 in every setting.
- SHAP (five-class): PM2.5 > PM10 > AQI > rainfall > PM2.5 rolling means. Binary: PM2.5 > AQI > rainfall > PM10 > wind.
- The district facts are unchanged: the north-west has AQI > 150 on 43–45% of days; the Chittagong Hill Tracts and Sunamganj on about 5%.

## 5. File map
| Path | What it is |
|---|---|
| `aqi_pipeline.py` | Main experiment: load, features, split, SMOTE, 14 models, metrics, McNemar, confusion matrices, ROC, SHAP |
| `select_ensemble.py` | Model selection: train 2023, validate 2024 (never touches 2025) |
| `test_pipeline.py` | Tests: no leakage (target = next day; train dates < test dates) + persistence baseline |
| `make_figures.py` | Paper figures + LaTeX tables generated from the CSVs |
| `tune.py` | LGBM/XGB random search (2023 train → 2024 val, MCC) → `tuned_params.json`, `results/tuning_log.csv` |
| `aggregate_seeds.py` | `results/seed_*/` → `results/multiseed_*.csv` + `paper/tables/multiseed_*.tex` (mean ± std) |
| `tuned_params.json` | Tuned LGBM/XGB settings per task (from Colab); `_*_val_MCC` = 2024 validation score |
| `results/seed_*/`, `results/multiseed_*.csv` | Per-seed outputs and their mean ± std |
| `colab_seeds.ipynb` | Colab notebook: tune → 5 seeds → aggregate → figures → zip download (resumable via Drive) |
| `results/` | `table_*.csv`, `cm_*.png`, `roc_*.png`, `shap_*.png`, `summary.json` (class counts, feature list) |
| `results_selection.txt` | 2024 validation scores used to choose Vote-XLCL |
| `figures/` | Fig. 1 pipeline, Fig. 2 Vote-XLCL, monthly AQI, district map, class distribution, model comparison |
| `paper/thesis.tex`, `paper/thesis.pdf`, `thesis_figures.py`, `figures/thesis/` | Thesis-style long version (89 pages) and its extra figures |
| `paper/main.tex`, `paper/main.pdf` | 6-page IEEE draft; the tables are pulled in from `paper/tables/*.tex` |
| `Bangladesh_64Districts_weather_Data/` | Dataset (64 CSVs), CC BY 4.0, Karim 2026, DOI 10.17632/rd5cdx9shp.1 |
| `README.md` / `RESULTS.md` / `PAPER_GUIDE.md` | Overview, results summary, section-by-section writing guide |
| `RESUME.md` / `CLAUDE.md` / `CHANGELOG.md` / `docs/REFERENCES.md` | Resume page, rules for Claude sessions, commit history, citation checklist |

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
12. 2026-12-21: the user ran `colab_seeds.ipynb` on Colab. The results (`aqi_colab_results/`) were merged into `results/`, `paper/tables/` and `tuned_params.json`. A bug in `fig_model_comparison` was fixed: the panels shared a y-axis, so the binary panel showed the multi-class model names, and the earlier draft was affected. Added a compact mean ± std table (`aggregate_seeds.compact`). Rewrote the abstract, methods (tuning, persistence, seeds), results (new "Robustness across seeds" subsection), limitations and conclusion, and checked every number against the CSVs. Removed the redundant class-distribution figure and merged the ROC and SHAP figures to stay at 6 pages. Deleted the outdated `run_log.txt` (the untuned run); the per-seed logs are in `results/seed_*.log`.
13. 2026-12-21: wrote a **thesis-style version** (`paper/thesis.tex` → `thesis.pdf`, 46 pages): title page, declaration and acknowledgement placeholders, abstract, abbreviations, 7 chapters (Introduction with RQ1–RQ5; Background and literature with a comparison table; Study area and data with EDA; Methodology with equations; Results; Discussion; Conclusion) and appendices (five-seed tables, reproducibility). New `thesis_figures.py` (plots only, no training) adds the correlation heatmap, boxplots by next-day class, district×month heatmap, class share by year, tuning progress, seed stability, plus the McNemar and descriptive-statistics tables. Added well-known method references (Breiman, Friedman, Freund–Schapire, Cover–Hart, Cortes–Vapnik, Platt, Rumelhart, Hyndman, He–Garcia, Bergstra–Bengio, Matthews, Cohen, Fawcett, Dietterich 2000, Inness/CAMS) **from memory: verify these before submitting**.
14. 2026-12-21: added resume docs: `RESUME.md` (start here), `CLAUDE.md` (rules auto-loaded by Claude Code), `CHANGELOG.md`, `docs/REFERENCES.md`; refreshed this log, README and PAPER_GUIDE.
15. 2026-12-24: extended the thesis from 46 to 87 pages without any training. `thesis_figures.py` gained `extended()` (16 figures, 9 tables; the confusion matrices are transcribed from `results/cm_*.png` and asserted against the CSVs). **Findings to remember:** (a) the PM2.5/PM10 ratio jumps from about 0.7 to 0.96 on 12-13 Nov 2024, the day CAMS moved to IFS cycle 49R1, so 93% of the training data are from before the break and the whole test year is after it; (b) 17 districts share a CAMS grid cell, giving 55 distinct pollution series, so the McNemar p-values are optimistic; (c) without SMOTE, Vote-XLCL finds fewer Very Unhealthy+ days than persistence (29.8% vs 61.8%); (d) dataset PM2.5 is about 1/4 to 3/4 of published ground values; (e) the AQI uses the pre-2024 EPA breakpoints. No model was changed in response. `paper/main.tex` has not been updated with these points.
16. 2026-12-30: the wording of all seven thesis chapters was revised on branch `humanize` (27-30 Dec) and the thesis rebuilt (89 pages, clean build). No training, tables or figures changed. A comparison with `main` found numbers and statements altered by the rewording; the ones found were then corrected at the user's request, with no other rewording. What is still open is in `RESUME.md`, step 2c.

## 7. TODO (in priority order)
- [ ] **Author names and affiliations** in `paper/main.tex`, and the title-page placeholders (student, ID, supervisor, department, university, date, acknowledgement) in `paper/thesis.tex`.
- [ ] **Literature review:** read the 7 cited papers yourself and add 2–5 more (search terms are in `PAPER_GUIDE.md`). Cite only papers you have read.
- [ ] **Verify the method references (section B)** in the thesis (checklist: `docs/REFERENCES.md`).
- [ ] **Reference `dhakaaqi2026`:** the Zenodo record gives only the user name `putriikrima2` and 2026. Updated in thesis.tex; still `% TODO` in main.tex.
- [ ] **Choose a venue** (ECCE, ICCIT, ICECTE, ICREST, STI…) and check its page limit and template.
- [x] Colab run done (2026-12-21): tuning + 5 seeds. Results merged and the paper fully updated (abstract, Table II tuned parameters, Tables III–VI seed 96 with a Persistence row, new Table VII mean ± std, all text numbers). The paper is 6 pages.
- [x] Persistence baseline is in every table and in the text.
- [ ] Optional: a real district map with a shapefile (the current map is a scatter plot of centroids).
- [ ] An AI-assistance disclosure, if the venue requires one.

## 8. Gotchas
- `select_ensemble.py` must be run from the repo root (it imports `aqi_pipeline`). Don't use `python -I`.
- LaTeX tables use `\csname @@input\endcsname` because a plain `\input` inside `tabular` breaks `\bottomrule`.
- Build with `pdflatex`. `tectonic` fails on the IEEE Times fonts.
- The final numbers come from **Colab** (`results/colab_versions.txt`: XGBoost 3.4.1 etc.). Local runs with other library versions can differ slightly. If you re-run, re-run `aggregate_seeds.py` and `make_figures.py`, then update the numbers written in the text of `main.tex`, `RESULTS.md` and this file.
- The Colab download folder `aqi_colab_results/` is git-ignored; its contents are already merged into the repo.
- Never change the model choice based on 2025 test scores. That would be data snooping.
