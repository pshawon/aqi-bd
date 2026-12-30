# Changelog

Newest first. Each entry = one pushed commit on `main` (https://github.com/pshawon/aqi-bd), unless another branch is named.

## 2026-12-30 (branch `humanize`)
- **Thesis reworded, chapters 1-7** (`2b90f10` to `223ecad`), then rebuilt: 89 pages, no LaTeX errors or undefined
  references. No experiments, tables or figures changed. Comparing with `main` showed that the rewording altered some
  numbers and statements; the ones found were corrected afterwards (see `RESUME.md`, step 2c).

## 2026-12-24
- **Thesis extended from 46 to 87 pages** (no training; all numbers from the raw data and `results/`): 16 new figures and
  new tables from `thesis_figures.py`, 17 new references, per-class / persistence / rank / cost analysis, district profiles,
  individual runs, feature glossary, code listings. New data findings: source-model break on 2024-11-12 (CAMS cycle 49R1),
  only 55 distinct pollution series for 64 districts, PM2.5 well below ground measurements. Corrected: SHAP order in the
  binary task, "balanced errors" with SMOTE, CAMS forecast (not reanalysis), unsupported brick-kiln claim.

## 2026-12-21
- **Docs for resuming** — `RESUME.md` (start here), `CLAUDE.md` (session rules), `CHANGELOG.md`,
  `docs/REFERENCES.md` (citation checklist); PROJECT_LOG, README and PAPER_GUIDE brought up to date.
- **`5af3c58` Thesis version** — `paper/thesis.tex/.pdf` (46 pages, 7 chapters + appendices), `thesis_figures.py`
  (6 new figures in `figures/thesis/`), McNemar and descriptive-statistics tables.
- **`f160953` Colab results integrated** — tuned LGBM/XGB (`tuned_params.json`), 5 seeds (96, 7, 42, 123, 2025),
  mean ± std tables, Persistence row in every table, "Robustness across seeds" section; fixed the model-comparison
  figure (binary panel showed multi-class labels); paper kept at 6 pages.

## 2026-12-19
- **`211efc5`** Persistence baseline, `tune.py` (random search 2023→2024 by MCC), `--seed/--params/--out` options,
  `aggregate_seeds.py`, `colab_seeds.ipynb` (heavy runs prepared for Colab, not run locally).
- **`2e0392d`** `PROJECT_LOG.md` resume guide.
- **`e74dd4e`** 6-page IEEE paper draft, figures, LaTeX tables, dataset added (CC BY 4.0, Karim 2026).
- **`5e94ce4`** Leakage-free pipeline: next-day target, chronological split, SMOTE on train only, 14 models,
  McNemar, SHAP; Vote-XLCL selected on 2024 validation.
