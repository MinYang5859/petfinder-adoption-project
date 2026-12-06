# PetFinder.my Adoption Prediction — Which listings should rescue staff review first?

MSBA 265 Final Project · Min Yang · University of the Pacific

A rescue coordinator can only review some adoption listings each week. This project
ranks listings by their estimated chance of **still being unadopted after 100 days**
and turns that ranking into a weekly review list. On listings from 1,119 rescuers the
model never saw, reviewing the top 20% of listings catches **286 of 705 long-wait
listings (40.6%)**, versus 222 for the P2 Decision Tree, 199 for a "fewest photos,
oldest pet" rule and about 141 for random review.

| Deliverable | Location |
|---|---|
| Final report (PDF / HTML) | `report/final_report.pdf`, `report/final_report.html` |
| Stakeholder PowerPoint | `presentation/final_stakeholder_presentation.pptx` |
| Source code | `src/` (package `src/petfinder/` + 4 scripts), `tests/` |
| Saved model + model card | `artifacts/model.joblib`, `artifacts/model_card.json` |
| Data provenance and dictionary | `data/README.md`, fictional sample in `data/sample/` |
| P1 revision: topic examples + infographic | `docs/p1_revision/p1_revision_topic_examples_and_infographic.pdf` |
| Feedback and revision log | `docs/feedback_revision_log.md` (also report Appendix A) |
| P1 exploratory notebook | `notebooks/01_p1_initial_eda.ipynb` |

## Quick start (all commands run from the repository root)

Tested on the author's Windows machine (Python 3.13.5, cmd in VS Code) and on Linux (Python 3.13).
Use Python 3.13 if another version fails to install.

### 1. Get the code
```text
git clone https://github.com/MinYang5859/petfinder-adoption-project.git
cd petfinder-adoption-project
git log -1 --oneline
```
Record the commit ID. Every command below assumes your terminal is in this folder
(the one that contains `README.md` and `requirements.txt`).

### 2. Create the environment and install dependencies

| Step | Windows (PowerShell or cmd) | macOS / Linux |
|---|---|---|
| Create | `py -m venv .venv` | `python3 -m venv .venv` |
| Install | `.venv\Scripts\python -m pip install -r requirements.txt` | `.venv/bin/python -m pip install -r requirements.txt` |
| Check | `.venv\Scripts\python -c "import sklearn, joblib; print(sklearn.__version__, joblib.__version__)"` | `.venv/bin/python -c "import sklearn, joblib; print(sklearn.__version__, joblib.__version__)"` |

Expected check output: `1.9.1 1.6.0`. The saved model must be loaded with scikit-learn 1.9.1.

To keep commands short you may activate the environment (`.venv\Scripts\Activate.ps1`,
`.venv\Scripts\activate.bat`, or `source .venv/bin/activate`) and then type `python`.
The tables below show the full interpreter path so they work without activation;
on macOS/Linux replace `.venv\Scripts\python` with `.venv/bin/python`.

### 3. Verify the saved model (no Kaggle data needed)
```text
.venv\Scripts\python src/load_and_test.py
.venv\Scripts\python -m pytest -q
```
Expected: the table of 8 fictional listings with predicted classes `[4, 1, 4, 4, 1, 3, 4, 4]`,
then `RESULT: PASS - reloaded model matches the saved run`; pytest reports `7 passed, 1 skipped`
(the skipped file holds the optional API tests; with `requirements-api.txt` installed it reports `12 passed`).

### 4. Try the product: a weekly review list
```text
.venv\Scripts\python src/score_listings.py data/sample/example_listings.csv --capacity 3
```
Expected: listings ranked by `long_wait_score`; `demo-03`, `demo-04` and `demo-08` are
marked `review_now=True`; output saved to `outputs/review_list.csv`. Any CSV with the
columns in `data/README.md` can be scored the same way.

### 5. Retrain and reproduce every number (needs Kaggle data)
Download `train.csv` as described in `data/README.md` and place it at `data/raw/train.csv`.
```text
.venv\Scripts\python src/train.py
.venv\Scripts\python src/load_and_test.py
.venv\Scripts\python src/monitor.py --demo
```
`train.py` takes about 1–2 minutes and is deterministic (`random_state=42`). Expected key lines:

```text
Listings: 14,993 | train 12,464 | test 2,529 | shared rescuers: 0
Selected by cross-validation: Random Forest (expanded)
      P2 Decision Tree (4 features)    0.3440    0.2409 0.2201         0.3149            0.4387
           Random Forest (expanded)    0.3749    0.2690 0.3133         0.4057            0.5652
Sample predictions: [4, 1, 4, 4, 1, 3, 4, 4]
```
It rewrites `artifacts/` (model, model card, monitoring reference), `outputs/`
(metrics, comparison, subgroup and importance tables) and `figures/final_*.png`.
`monitor.py --demo` should print `[OK] heldout_rescuers` and `[INVESTIGATE] simulated_shift`.

### Expected held-out results

| Approach | Accuracy | Macro F1 | QWK | Long-wait listings caught at 20% review |
|---|---:|---:|---:|---:|
| Majority baseline | 27.88% | 0.0872 | 0.0000 | — |
| Simple rule (fewest photos, oldest) | — | — | — | 199 of 705 (28.2%) |
| P2 Decision Tree (4 features) | 34.40% | 0.2409 | 0.2201 | 222 of 705 (31.5%) |
| Decision Tree (expanded) | 35.55% | 0.2522 | 0.3071 | 267 of 705 (37.9%) |
| **Random Forest (expanded, final)** | **37.49%** | **0.2690** | **0.3133** | **286 of 705 (40.6%)** |

## Repository layout
```text
petfinder-adoption-project/
├── README.md, requirements.txt, requirements-api.txt, Dockerfile
├── src/
│   ├── petfinder/            reusable package
│   │   ├── config.py         paths, feature lists, constants (change settings here)
│   │   ├── data.py           load, validate, rescuer-grouped split
│   │   ├── features.py       feature preparation used inside the saved pipeline
│   │   ├── models.py         candidate pipelines and tuning grids
│   │   ├── evaluation.py     5-class metrics, review-list metrics, bootstrap, subgroups
│   │   ├── scoring.py        ranked review list (product logic)
│   │   ├── monitoring.py     drift (PSI) and quality checks
│   │   ├── figures.py        report figures
│   │   └── service.py        logic behind the optional API
│   ├── train.py              train / compare / save
│   ├── load_and_test.py      fresh-process reload test
│   ├── score_listings.py     weekly review list
│   └── monitor.py            MLOps check
├── tests/                    7 core tests (no Kaggle data needed) + 5 optional API tests
├── artifacts/                model.joblib, model_card.json, reference_profile.json
├── data/README.md            source, access, dictionary;  data/sample/ fictional rows;  data/raw/ (git-ignored)
├── outputs/                  metrics.json, model_comparison.csv, subgroup_check.csv, feature_importance.csv, monitoring/
├── figures/                  P1 EDA figures + final_*.png
├── notebooks/01_p1_initial_eda.ipynb
├── report/                   final_report.md/.html/.pdf, build_report.py
├── presentation/             final_stakeholder_presentation.pptx
├── docs/                     p1_revision/, diagrams/, evidence/, feedback_revision_log.md, build_docs.py
└── api/app.py                optional FastAPI service
```

## P1 notebook
Place all four Kaggle CSVs in `data/raw/`, open `notebooks/01_p1_initial_eda.ipynb` in
VS Code or Jupyter, select the `.venv` kernel and Run All. Expected: 14,993 rows, zero
missing `AgeGroup`/`FeeGroup`/`PhotoGroup` values, and five figure checks returning `True`.
If the kernel is missing: `.venv\Scripts\python -m ipykernel install --user --name petfinder --display-name "Python (PetFinder)"`.

## Optional extensions (bonus)
- **MLOps monitoring — verified.** `src/monitor.py` (see step 5). Status rules: PSI 0.10–0.25 or
  flag-rate change > 5 points → WATCH; PSI > 0.25, schema errors, or review-list recall more than
  10 points below the held-out value → INVESTIGATE (check the data feed, then retrain). Each run is
  appended to `outputs/monitoring/monitoring_log.csv`.
- **FastAPI — verified.** `.venv\Scripts\python -m pip install -r requirements-api.txt`, then
  `.venv\Scripts\python -m uvicorn api.app:app --port 8000` and open http://127.0.0.1:8000/docs.
  `GET /health` returns `{"status":"ok","model":"Random Forest (expanded)"}`; `POST /score` with
  `{"listings": [...], "capacity": 2}` returns the ranked list; an invalid code such as `"Type": 9`
  returns HTTP 422. `tests/test_api.py` checks all of this (`12 passed` with the extras installed).
  Stop the server with Ctrl+C.
- **Docker — verified.** Start Docker Desktop, then from the repository root:
  1. Build: `docker build -t petfinder-api .` (note the final dot). The image installs the pinned
     dependencies and copies `src/`, `api/`, `data/sample/` and the saved model from `artifacts/`;
     the Dockerfile itself contains only build instructions.
  2. Reproducible test inside the container: `docker run --rm petfinder-api python src/load_and_test.py`
     → expected last line `RESULT: PASS - reloaded model matches the saved run`.
  3. Run the API: `docker run --rm -p 8000:8000 petfinder-api`, open http://127.0.0.1:8000/health,
     stop with Ctrl+C.
- Screenshots of these checks: `docs/evidence/` (index in `docs/evidence/README.md`).

## Rebuilding the documents
- P1 revision PDFs and diagram PNGs: `python docs/build_docs.py` (needs Chrome or Edge and `pip install pypdf`).
  Edit only the `.html` sources in `docs/`, save, then rerun; the script overwrites every output and checks page counts.
- Final report: `python report/build_report.py` (see `report/`).

## Checkpoint history
| Checkpoint | Permanent link |
|---|---|
| P1 submission (Nov 4) | https://github.com/MinYang5859/petfinder-adoption-project/tree/p1-submission |
| P2 version reviewed by the instructor | https://github.com/MinYang5859/petfinder-adoption-project/tree/p2-reviewed |
| Final delivery | https://github.com/MinYang5859/petfinder-adoption-project/tree/final-delivery |

How P1 and P2 feedback was addressed: `docs/feedback_revision_log.md`.

## Peer validation checklist
- [ ] Clone, record the commit ID, create `.venv`, install, check `1.9.1 1.6.0`.
- [ ] `src/load_and_test.py` prints `RESULT: PASS` **before** retraining; `pytest -q` shows `7 passed, 1 skipped`.
- [ ] `src/score_listings.py … --capacity 3` marks demo-03, demo-04, demo-08.
- [ ] With `data/raw/train.csv`: `src/train.py` shows 12,464 / 2,529 / 0 shared rescuers and the table above.
- [ ] Run `src/load_and_test.py` again → `PASS` with the newly trained model.
- [ ] `src/monitor.py --demo` → `[OK]` then `[INVESTIGATE]`.
- [ ] Record OS, Python version, outputs and any differences in the Assignment Validation form, then sign.

## Known limitations
Associations, not causes; 419 of 705 long-wait listings are still missed at 20% capacity;
same-day adoptions are never predicted; cats and pets under six months are under-flagged;
historical Malaysian data from 2018–2019; final numbers come from one rescuer-held-out split
(with bootstrap intervals). Details: report Section 9.

## Troubleshooting
| Symptom | Fix |
|---|---|
| `FileNotFoundError ... data/raw/train.csv` | Only steps 5 and the notebook need it; follow `data/README.md`. Steps 3–4 work without it. |
| `No module named petfinder` | Run scripts as `python src/<script>.py` from the repository root (the scripts add `src/` to the path). |
| Reload warning about scikit-learn version | Install exactly `scikit-learn==1.9.1` (`pip install -r requirements.txt`). |
| PowerShell blocks activation | Skip activation and use `.venv\Scripts\python ...` as shown. |
| Different numbers after retraining | Check the commit, `train.csv` (14,993 rows) and library versions; report differences on the form. |

## References
PetFinder.my. (2018). *PetFinder.my adoption prediction* [Data set]. Kaggle. https://www.kaggle.com/competitions/petfinder-adoption-prediction
Full reference list: report Section 10.
