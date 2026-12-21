# CLAUDE.md: instructions for Claude Code sessions in this repository

Start every session by reading `RESUME.md` (current state + next steps), then run `git status` and `git log --oneline | head -5`.
For history and the reasons behind decisions, see `PROJECT_LOG.md`.

## Project
Next-day US-EPA AQI category prediction for 64 Bangladesh districts (binary AQI>150 + 5-class, imbalanced vs SMOTE,
12 models + Stack-LDXR + proposed Vote-XLCL + Persistence). Experiments are FINISHED; current work is writing.
Deliverables: `paper/main.tex` (6-page IEEE conference paper) and `paper/thesis.tex` (46-page thesis).

## Hard rules
- **Do NOT run heavy training locally** (aqi_pipeline full runs, tune.py, multi-seed). The user's Mac is for editing,
  figures and LaTeX. Heavy runs go to Colab via `colab_seeds.ipynb`. Never start them without asking.
- Never choose/tune/change a model based on 2025 test results (data snooping). Vote-XLCL was fixed on 2024 validation.
- Never use same-day PM2.5/PM10 to predict same-day AQI; target is t+1. SMOTE on training data only.
- Every number written in the paper/thesis/RESULTS.md must be checked against `results/*.csv` / `results/multiseed_*.csv`.
- Cite only verified references; update `docs/REFERENCES.md` when adding one.
- Mask any password/token the user pastes; never put tokens in notebooks or committed files.
- Don't push from Colab; push from the Mac. `aqi_colab_results/` is git-ignored.

## Commands
- Tests: `.venv/bin/python -m pytest -q test_pipeline.py` (expect 2 passed)
- Figures/tables (fast, no training): `python make_figures.py`, `python thesis_figures.py`, `python aggregate_seeds.py`
- Build: `cd paper && pdflatex main.tex` (×2); `pdflatex thesis.tex` (×3). Use pdflatex, not tectonic.
  Then remove `*.aux *.log *.out *.toc *.lof *.lot`.
- Check PDF pages: render with pymupdf (`fitz`); pdftoppm is not installed.

## LaTeX gotchas
- Inside `tabular`, include tables with `\csname @@input\endcsname tables/x.tex` (plain `\input` breaks `\bottomrule`).
- After `\\` never start a line with `[` (LaTeX reads it as spacing): write `\\ {}[Placeholder]`.
- Thesis has no titlesec/tocbibind/enumitem (not installed); chapter heads are redefined in the preamble.

## Commits
Detailed messages; the user usually asks to "commit and push". Update `RESUME.md`, `CHANGELOG.md` and the
`PROJECT_LOG.md` work log when something meaningful changes.
