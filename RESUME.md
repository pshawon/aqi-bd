# ▶ RESUME HERE: AQI-BD research project

**Read this file first** when you come back to this project, whether that's you, a co-author or a new Claude session.
For the full history and all the reasons behind decisions, see [`PROJECT_LOG.md`](PROJECT_LOG.md).

| | |
|---|---|
| **Last updated** | 2026-12-30 |
| **Repository** | https://github.com/pshawon/aqi-bd (branch `main`; the reworded thesis is on branch `humanize`, not merged yet) |
| **Local folder** | `~/AQIResearch` (MacBook Air M2) |
| **Latest commit when written** | thesis rebuild on `humanize` (after `223ecad`); run `git log` for the newest |
| **Stage** | ✅ Experiments finished · ✅ Conference draft (6 pages) · ✅ Thesis draft (89 pages, all 7 chapters reworded) · ⏳ Author details, literature review, reference checks |

---

## 1. What this project is (30 seconds)
The project predicts **tomorrow's US-EPA air-quality (AQI) category** for **all 64 districts of Bangladesh** from today's weather and pollution data (70,144 district-days, 2023–2025). It follows the process of the lung-cancer paper by Paul et al. (ECCE 2025): a **binary + multi-class** task, **with and without SMOTE**, **12 models + ensembles**. The method is stricter (leakage-free) so that the results hold up in peer review.

**Proposed model:** **Vote-XLCL**, a soft vote of XGBoost, LightGBM, CatBoost and Logistic Regression.

## 2. Final results (do not change these numbers without re-running)
Test set: all of 2025 (23,360 district-days). Mean ± std accuracy over 5 seeds (96, 7, 42, 123, 2025), tuned LGBM/XGB, run on Google Colab.

| Setting | **Vote-XLCL** | Tuned XGB | Tuned LGBM | Persistence ("tomorrow = today") |
|---|---|---|---|---|
| Binary (AQI > 150), imbalanced | **0.939 ± 0.000** | 0.937 | 0.938 | 0.895 |
| Binary, SMOTE | **0.937 ± 0.001** | 0.936 | 0.937 | 0.895 |
| 5-class, imbalanced | 0.844 ± 0.001 | **0.845** | 0.840 | 0.742 |
| 5-class, SMOTE | 0.833 ± 0.001 (best macro-F1 **0.798**) | **0.835** | 0.830 | 0.742 |

**Honest headline:** Vote-XLCL is the only model in the top 2 of all 20 runs and has the best AUC in every setting (0.976–0.986). It beats persistence by +4.4 points (binary) and +10.2 points (5-class). Tuned XGB ties it on the 5-class task (significantly better in only 2 of 10 runs). SMOTE raises Very-Unhealthy recall from **29.8% to 81.3%**. The reference paper's Stack-LDXR ranks 10th or lower of 15 everywhere.

## 3. Deliverables
| File | What it is | Status |
|---|---|---|
| `paper/main.pdf` (`main.tex`) | 6-page IEEE conference paper | Draft complete; needs author names |
| `paper/thesis.pdf` (`thesis.tex`) | 89-page thesis (7 chapters + appendices) | Reworded on `humanize`; needs the fixes in step 2c and title-page details |
| `RESULTS.md` | Results summary | Final |
| GitHub repository | Code, data, results and figures | Up to date |

## 4. Next steps (in priority order)
- [ ] **1. Fill in the placeholders.** `paper/main.tex`: author names and affiliations. `paper/thesis.tex`: student name, ID, supervisor, department, university, date and acknowledgement (search for `[`).
- [ ] **2. Verify the references.** Follow the checklist in [`docs/REFERENCES.md`](docs/REFERENCES.md). Most method references now match Crossref; a few are still open.
- [ ] **2b. Bring `paper/main.tex` in line with the thesis:** the SHAP order (PM10 is second only in the five-class task), the CAMS break of 12 Nov 2024, the 55 distinct pollution series, and the `dhakaaqi2026` entry.
- [ ] **2c. Fix facts that the rewording changed in `paper/thesis.tex`** before merging `humanize` (compare with `git diff main humanize -- paper/thesis.tex`; line numbers as of 2026-12-30). This list is not a full proofread:
  - line 61: "811 days or 701 days in each year" is wrong (366 days in 2024, 365 in 2023 and 2025).
  - line 63: persistence recall is 61.8% and the ensemble without SMOTE 29.8%; the text gives 63.2% and 61.8%. It also says tuned XGB has the best five-class AUC; Vote-XLCL does.
  - line 118: Dhaka is the third most polluted *capital*, not the most polluted city; "more than 24 hours per day" is impossible.
  - line 297: Xu et al. forecast air quality, not traffic volume; the citation for Tırınk is missing there.
  - line 650: "number of students" should be samples, and one sentence is repeated.
  - line 963: persistence recall is 61.8%, not 75.3%.
  - line 1003: 2 of 3,663 errors is 0.05% and 1 of 3,876 is 0.03%, not 0.02.
  - line 1005: the 713 Unhealthy days were predicted as USG, an error towards too *little* caution.
  - line 1103: "identifying the presence of SMOTE" should be detecting Very Unhealthy+ days with SMOTE.
  - line 1176: tuned XGB does beat persistence; it was Vote-XLCL that it did not consistently beat.
- [ ] **3. Read the newly cited papers.** The thesis now cites 17 more sources (`docs/REFERENCES.md`, section C); most were checked by metadata and abstract only. Cite only papers you have actually read.
- [ ] **4. Choose a venue** (ECCE, ICCIT, ICECTE, ICREST, STI or QPAIN). Check the page limit, whether review is double-blind (if so, hide the GitHub link) and the AI-disclosure policy.
- [ ] **5. Get feedback from your supervisor or a co-author.**
- [ ] Optional: a real district map with a shapefile, or multi-day forecasts.

## 5. How to resume, by situation

### A. "I just want to edit the paper or thesis text"
```bash
cd ~/AQIResearch && git pull
# edit paper/main.tex or paper/thesis.tex, then:
cd paper && pdflatex main.tex && pdflatex main.tex          # conference paper
pdflatex thesis.tex && pdflatex thesis.tex && pdflatex thesis.tex   # thesis (3 runs for the table of contents)
rm -f *.aux *.log *.out *.toc *.lof *.lot
```
(You can also upload the `paper/` folder together with `figures/` and `results/` to Overleaf.)

### B. "I want to redraw figures or tables" (fast, no training)
```bash
cd ~/AQIResearch && source .venv/bin/activate
python make_figures.py        # figures/ + paper/tables/*.tex
python thesis_figures.py      # figures/thesis/ + McNemar and descriptive tables
python aggregate_seeds.py     # 5-seed mean ± std tables
```

### C. "I want to re-run the experiments" (heavy: use Colab, not the Mac)
1. Open https://colab.research.google.com/github/pshawon/aqi-bd/blob/main/colab_seeds.ipynb
2. In Colab, run `git pull` first (the Drive copy may be old). Then choose **Runtime → Run all** (about 3–4 hours; it can resume after a disconnect).
3. Download the zip, unzip it on the Mac, and ask Claude to merge it and update the paper.
4. **Do not `git push` from Colab.** Push from the Mac only.

### D. Starting a new Claude Code session: paste this prompt
```
I'm resuming my AQI-BD research project in ~/AQIResearch (repo pshawon/aqi-bd).
Read RESUME.md, CLAUDE.md and PROJECT_LOG.md first, then run `git status`
and `git log --oneline | head -5`. The experiments are finished, and the
conference paper (paper/main.tex) and thesis (paper/thesis.tex) are drafted.
Today I want to: <describe the task>.
```

## 6. Rules that must not be broken
1. **Never pick or tune a model using the 2025 test results.** That is data snooping, and reviewers reject it.
2. **SMOTE only on the training data.** Never apply it before the split.
3. **Never use same-day PM2.5/PM10 to predict same-day AQI.** The target is always the next day.
4. **Heavy training runs go on Colab**; the Mac is for editing, figures and LaTeX.
5. **Every number in the paper must come from `results/`.** Check it again after any re-run.
6. **Cite only references you have verified.**

## 7. Where else to look
| File | Use it for |
|---|---|
| [`PROJECT_LOG.md`](PROJECT_LOG.md) | Full history, all decisions and reasons, file map, gotchas |
| [`CLAUDE.md`](CLAUDE.md) | Instructions that future Claude Code sessions load automatically |
| [`CHANGELOG.md`](CHANGELOG.md) | What changed in each commit |
| [`docs/REFERENCES.md`](docs/REFERENCES.md) | Verification status of every citation |
| [`PAPER_GUIDE.md`](PAPER_GUIDE.md) | Writing guide, venues and honesty checklist |
| [`RESULTS.md`](RESULTS.md) | Final results and how to describe them |
| [`README.md`](README.md) | Public overview of the repository |
