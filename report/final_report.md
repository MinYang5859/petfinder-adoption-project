---
title: "Which Adoption Listings Should Rescue Staff Review First?"
subtitle: "PetFinder.my Adoption Prediction — Final Business Report"
author: "Min Yang · MSBA 265 Applied Analytics · Professor Shyla Solis · University of the Pacific"
date: "December 2026"
---

## 1. Executive summary

**Problem.** Rescue coordinators cannot review every adoption listing every week. Listings that will sit unadopted for more than 100 days are the ones that most need attention, but they are not obvious when a listing is posted.

**What I built and tested.** Using 14,993 historical PetFinder.my listings, I built a model that gives every new listing a *long-wait score* — the estimated chance that it will still be unadopted after 100 days — and a small tool (`src/score_listings.py`) that turns those scores into a ranked weekly review list. I tested everything on listings from 1,119 rescuers the model never saw during training.

**Main result.** If a coordinator reviews the top 20% of listings, the final Random Forest puts **286 of the 705 long-wait listings (40.6%)** on the review list. At the same workload, the P2 Decision Tree caught 222 (31.5%), a simple "fewest photos, oldest pet first" rule caught 199 (28.2%), and reviewing at random would catch about 141 (20%). More than half (56.5%) of the listings on the model's list really did wait more than 100 days, about twice the 27.9% base rate. The gain over the P2 tree is +9.1 percentage points (95% interval +5.5 to +14.0, resampling rescuers).

**Recommendation.** Run a 6–8 week staff-led pilot: each week, score new listings, review a fixed number from the top of the list, record what staff change, and compare adoption times with listings handled the usual way. Do not use the score to decide which animals receive care; use it only to order listing reviews. Two cautions: the model rarely flags cats and very young animals even when they do wait long, and it never predicts same-day adoption.

## 2. Business context and objective

**Stakeholder.** A rescue coordinator for a PetFinder.my rescuer group or shelter partner. The coordinator decides how the team spends limited weekly review time: checking that listings are still active, improving photos and descriptions, or promoting a pet.

**Decision.** *Which listings should we review first this week?* Today the realistic alternatives are reviewing in posting order (equivalent to random with respect to outcome) or using a common-sense rule such as "listings with few photos first."

**Objective and success measure.** Build a ranking that, at a fixed review workload, puts more long-wait listings (AdoptionSpeed class 4, *not adopted after 100 days*) on the review list than the alternatives. The primary measure is **review-list recall at 20% capacity**: the share of all long-wait listings that appear in the top 20% of the ranking. I also report the five-class metrics used in P2 (accuracy, macro F1, quadratic weighted kappa) so results remain comparable with earlier checkpoints.

**Why it matters.** In the United States alone, 5.8 million dogs and cats entered shelters and rescues in 2025 and 4.2 million were adopted, and dogs — especially large dogs — have been staying longer than five years ago (ASPCA, 2026). Malaysian figures are not available in my sources, but the scale shows why rescue time is a scarce resource.

## 3. Individual project ownership

This is an individual project. I chose the topic, dataset, stakeholder framing and method; built and ran all code in the repository on my own machine, with the AI assistance described at the end of Section 10; checked every result; and produced the report, figures, diagrams and stakeholder presentation.

**Why I chose this problem.** Animals that wait a long time in foster care or at a rescue centre can face outcomes that should be avoidable, such as unnecessary euthanasia and preventable behavioural and psychological problems. I believe the chance of adoption should not belong only to the most photogenic animals; every animal deserves the same opportunity. Better sorting and clearer listing information can help people avoid unnecessary downstream costs and improve each animal's chances. Shelters and rescue centres with faster turnover also lower the opportunity cost of the space and resources each rescue occupies, so staff are less often forced to decide, because space is limited, whether an animal can be taken in at all.

Across the three checkpoints my responsibilities were: P1 — data profiling and exploratory analysis of type, age, fee and photos; P2 — a rescuer-held-out split, a majority baseline, a shallow Decision Tree, and a save/reload demonstration; Final — restructuring the code into a tested Python package, expanding the features, tuning and comparing models with cross-validation, translating results into a review-list decision, adding monitoring and an API, and addressing instructor feedback (Appendix A).

## 4. Topic and industry context

Supervised learning with decision trees began in survey research: Morgan and Sonquist's 1963 AID program split survey respondents into groups that differ in an outcome, the first published regression-tree algorithm (Loh, 2014; Morgan & Sonquist, 1963). Breiman et al. (1984) formalised classification and regression trees (CART); Quinlan (1986) introduced ID3 and named medical diagnosis as a typical task; and Breiman (2001) showed that a *random forest* — many randomised trees voting together — is usually more accurate than a single tree. Scikit-learn made these methods freely available in Python (Pedregosa et al., 2011).

In animal welfare, researchers have trained logistic regression, neural networks, gradient boosting and random forests to predict how long an animal will stay in a shelter and used the predictions to plan placements (Bradley & Rajendran, 2021). PetFinder.my itself ran a 2018–2019 Kaggle competition with RM 100,000 in prizes so that "shelters and rescuers can find homes faster" (PetFinder.my, n.d.). That competition also shows the main risk of this kind of work: the original winning team was disqualified after it was found to have used leaked test data (Vice, 2020). For this reason my evaluation holds out entire rescuers rather than random rows.

![P1 revision: one-page topic infographic (full-size PDF in `docs/p1_revision/`).](../docs/p1_revision/infographic.png){width=78%}

**Figure 1.** One-page infographic created to address P1 feedback. It summarises origins, practical uses, value and risks, and why the topic fits this project. The topic examples for all six course topics are in the same PDF.

## 5. Data and preparation

**Source and access.** PetFinder.my Adoption Prediction competition on Kaggle (PetFinder.my, 2018). The labeled `train.csv` is downloaded after accepting the competition rules; it is **not** redistributed in the repository. `data/README.md` gives access steps and a data dictionary, and `data/sample/example_listings.csv` contains eight *fictional* listings so the saved model can be tested without Kaggle access.

**Unit of analysis.** One row is one adoption listing (14,993 rows, 24 columns, 5,595 rescuers). Some listings describe a group of animals (`Quantity` > 1).

**Target.** `AdoptionSpeed`, five ordered classes: 0 same day; 1 within 1–7 days; 2 within 8–30 days; 3 within 31–90 days; 4 no adoption after 100 days. Class 4 is 28.0% of listings and class 0 only 2.7% (P1).

**Inputs.** The 19 structured fields that P1 proposed (type, age, breeds, gender, three colours, maturity size, fur length, vaccinated, dewormed, sterilized, health, quantity, fee, state, video count, photo count), all known when a listing is posted, plus three simple profile-completeness features built inside the model pipeline:

| Feature | Built from | Reason |
|---|---|---|
| `DescriptionWords` | `Description` | Longer descriptions may signal a more complete profile |
| `HasName` | `Name` | P1 found 8.4% of names missing; "No Name Yet" also counts as no name |
| `IsMixedBreed` | `Breed1`, `Breed2` | Breed code 307 or two different breeds |

**Cleaning decisions.** No rows were removed. The only missing values are in `Name` (1,265) and `Description` (13); both are handled by the engineered features. Unusually high ages (up to 255 months, P1) were kept because there is no evidence that they are errors; trees are not sensitive to extreme values. Coded fields (breed, colour, state) are left as integer codes, which tree models can split on directly. `PetID` and `RescuerID` are never used as model inputs; `RescuerID` is used only to split the data. I deliberately did **not** use the number of listings per rescuer, even though it improved accuracy in exploratory runs, because it is computed from the whole dataset, including listings posted later.

**Validation.** `src/petfinder/data.py` checks that required columns exist, that coded fields fall inside the ranges in the Kaggle data description, and that counts are not negative. The same check protects the scoring tool and the optional API.

## 6. Method and implementation

1. **Hold out new rescuers.** `GroupShuffleSplit` (20% of rescuers, `random_state=42`, identical to P2) gives 12,464 training listings from 4,476 rescuers and 2,529 test listings from 1,119 different rescuers; zero rescuers appear in both sets.
2. **Candidates.** (a) majority-class baseline; (b) the exact P2 Decision Tree (4 features, depth 4); (c) an expanded Decision Tree; (d) an expanded Random Forest (300 trees), as planned in P1 "if time allows"; and (e) a non-model rule — fewest photos first, then oldest pet.
3. **Tuning without touching the test set.** Each expanded model is tuned with 5-fold `GroupKFold` on the training rescuers only, using the business measure (recall at 20% review capacity) as the score. Small grids keep the search explainable: tree depth 3–8 × minimum leaf size 20/50/100; forest minimum leaf size 5/10/20 × features per split √p or 50%.
4. **Pre-specified selection rule.** Choose the candidate with the highest cross-validated recall at 20%. The Random Forest won (0.402 vs 0.380 for the expanded tree and 0.300 for the P2 tree).
5. **One pipeline artifact.** Feature preparation and the forest are saved together as one scikit-learn `Pipeline` (`artifacts/model.joblib`), with a model card recording inputs, outputs, thresholds, held-out metrics and library versions.
6. **From score to action.** `score_listings.py` ranks listings by long-wait score, marks the top *N* the coordinator can review, labels listings above the held-out 20% threshold (score ≥ 0.429) as "High" priority, and adds a short checklist of profile gaps (no photos, short description, no name, vaccination "not sure"). The checklist describes the listing; it does not claim that fixing a gap will speed adoption.

![Data-to-action pipeline with completed (solid blue) and planned (dashed orange) steps.](../figures/final_pipeline.png)

**Figure 2.** Complete pipeline. Data from Kaggle are prepared in Python, split by rescuer, modeled with scikit-learn, evaluated, and saved with joblib. The scoring tool produces the review list; the coordinator's review, decisions and outcome logging are the proposed pilot. The monitoring script checks each new batch and signals when to retrain, which feeds refreshed data back to the start.

## 7. Evaluation and findings

**Why these metrics.** The coordinator's decision is a ranking at fixed capacity, so the headline measure is how many long-wait listings land on the review list (recall) and how many reviews are "well spent" (precision). Accuracy is reported for continuity but can look acceptable while missing small classes.

**Table 1.** Held-out results (2,529 listings from 1,119 unseen rescuers; 705 long-wait listings).

| Approach | Accuracy | Macro F1 | QWK | Long-wait listings caught at 20% review (recall) | Share of reviews that were long-wait (precision) |
|---|---:|---:|---:|---:|---:|
| Majority baseline (always class 4) | 27.88% | 0.087 | 0.000 | — (flags every listing) | — |
| Simple rule: fewest photos, oldest | — | — | — | 199 (28.2%) | 39.3% |
| P2 Decision Tree (4 features) | 34.40% | 0.241 | 0.220 | 222 (31.5%) | 43.9% |
| Decision Tree (expanded, depth 8) | 35.55% | 0.252 | 0.307 | 267 (37.9%) | 52.8% |
| **Random Forest (expanded) — final** | **37.49%** | **0.269** | **0.313** | **286 (40.6%)** | **56.5%** |

The P2 tree reproduces exactly (34.40%, 870 of 2,529 correct), confirming that the restructured code is equivalent. Adding the 18 extra listing details helps more than changing the algorithm: the expanded tree gains 6.4 points of recall over the P2 tree, and the forest adds another 2.7.

![Bar chart of long-wait listings caught at 20% review.](../figures/final_review_list_comparison.png){width=80%}

**Figure 3.** At the same workload of 506 reviews, the final model puts 286 long-wait listings on the list, compared with 222 for the P2 tree, 199 for the photo/age rule and about 141 for random review. Interpretation: the model doubles the hit rate of random review but still misses most long-wait listings (419 of 705), so it should order reviews, not replace them.

![Recall versus review capacity.](../figures/final_capacity_curve.png){width=78%}

**Figure 4.** The model's advantage holds across workloads. Reviewing 10% of listings catches 22.1% of long-wait listings (precision 61.7%); 30% catches 55.2% (precision 51.3%). The coordinator can choose the capacity; the curve shows what each choice buys.

**Uncertainty.** Resampling whole rescuers 1,000 times gives a 95% interval of 36.9%–44.0% for the final model's recall at 20%, and +5.5 to +14.0 points for its gain over the P2 tree. The improvement is therefore unlikely to be an accident of which rescuers were held out, but the exact size is uncertain.

![Confusion matrix of the final model.](../figures/final_confusion_matrix.png){width=58%}

**Figure 5.** Five-class predictions of the final model. Like the P2 tree, it never predicts same-day adoption (all 61 class-0 listings are missed) and confuses neighbouring classes 1–3 often. It identifies 484 of 705 class-4 listings as class 4 when used as a classifier, but for the review list the ranked score is more useful than the single predicted class.

![Permutation importance.](../figures/final_feature_importance.png){width=78%}

**Figure 6.** Shuffling a field and measuring the drop in review-list recall shows what the model relies on: age (−13.2 points), primary breed (−8.4) and photo count (−2.6) matter most; fee, video count and health have almost no effect. These are associations in historical data, not proof that changing a field would change the outcome.

**Subgroup check.** The model flags 27.1% of dog listings but only 12.8% of cat listings, and it catches 51.6% of long-wait dogs but only 26.5% of long-wait cats (whose long-wait rate is 24.8%). Similarly, only 8.0% of pets aged 0–5 months are flagged although 21.2% of them wait more than 100 days (recall 20.8%), versus 62.2% recall for pets aged 12–35 months. A coordinator using the list alone would under-review young animals and cats; Section 9 proposes a simple safeguard.

**What the findings mean for the stakeholder.** With a fixed review budget, ordering listings by the model's score is a better use of staff time than posting order or a photo/age rule. The score is a prioritisation aid with clear blind spots, not a prediction to share with adopters or to decide care.

## 8. Advanced component and reproducibility

**Save and reload.** `python src/load_and_test.py` loads `artifacts/model.joblib` in a fresh Python process (no Kaggle data needed), scores the eight fictional listings in `data/sample/example_listings.csv`, and compares predictions and scores with the values recorded in `artifacts/model_card.json` at training time. Expected output ends with `RESULT: PASS - reloaded model matches the saved run`. The same check runs in the automated tests (`python -m pytest -q`: 7 core tests, plus 5 API tests when the optional extras are installed, 12 passed).

**Product demonstration.** `python src/score_listings.py data/sample/example_listings.csv --capacity 3` prints a ranked list; the top three (a nameless adult dog with no photos, an adult dog with one photo, and a senior dog) are marked for review, and the file is saved to `outputs/review_list.csv`.

**MLOps monitoring (bonus).** `python src/monitor.py --demo` compares new batches against a reference profile saved at training time using the Population Stability Index for every feature and for the score, the share of listings above the High threshold, and — when outcomes are known — review-list recall. Rules: PSI 0.10–0.25 or a flag-rate change above 5 points → WATCH; PSI above 0.25, schema errors, or recall more than 10 points below the held-out value → INVESTIGATE (check the data feed, then retrain). Evidence: the held-out rescuers return **OK**; a simulated broken feed (photos missing for 40% of listings and ages entered in weeks) returns **INVESTIGATE**, with Age PSI 4.39, PhotoAmt PSI 1.32, flag rate 59.5% vs 21.7%, and recall falling to 29.5%. Every check is appended to `outputs/monitoring/monitoring_log.csv`.

**API and Docker (bonus).** `api/app.py` (FastAPI) exposes the same scoring code as a `/score` endpoint with an interactive `/docs` page. Requests are checked twice: the request schema rejects wrong types or negative values, and the project's own validation rejects valid integers that are not valid codes (for example `Type: 9`); both return HTTP 422 with a readable message. On the author's Windows machine the API returned `{"status":"ok","model":"Random Forest (expanded)"}` at `/health`, scored fictional listing demo-03 at 0.6783 (High, review now) exactly as the command-line tool does, and returned 422 for `Type: 9`. The `Dockerfile` installs the pinned dependencies and copies the code and the saved model into the image (the Dockerfile holds instructions only, no weights). `docker build` completed; the reload test run inside the container (`docker run --rm petfinder-api python src/load_and_test.py`) printed `RESULT: PASS`; and the container answered `/health` with HTTP 200. Key screenshots are in Appendix C; the full set is in `docs/evidence/`.

**Rerun everything.** From the repository root: create the virtual environment, `pip install -r requirements.txt`, place `train.csv` in `data/raw/`, then run `python src/train.py` (under a minute on the author's laptop), `python src/load_and_test.py`, `python src/score_listings.py data/sample/example_listings.csv --capacity 3` and `python src/monitor.py --demo`. Results are deterministic (`random_state=42`) and were reproduced exactly on Windows (Python 3.13.5) and Linux (Python 3.13). The artifact must be loaded with scikit-learn 1.9.1 and joblib 1.6.0.

## 9. Recommendation, limitations and next steps

**Recommendation.** Pilot the review list for 6–8 weeks with one or two rescuer groups:

1. Each week, run the scoring tool on new listings and review a fixed number *N* that fits staff time (start with about 20% of new listings).
2. **Safeguard for blind spots:** reserve a small part of *N* (for example two slots) for cats and pets under six months that the model did not flag, chosen by the coordinator.
3. Record for each reviewed listing: what was changed (photos, description, promotion, nothing), minutes spent, and days to adoption.
4. Compare adoption times with listings reviewed the usual way. Continue only if reviewed long-wait listings are adopted measurably faster for the time spent.

**Limitations.**

- *Associations, not causes.* The model does not show that adding photos or lowering fees would speed adoption; the pilot is needed to test whether reviews help.
- *Missed listings.* Even at 20% capacity, 419 of 705 long-wait listings are not on the list, and same-day adoptions are never predicted.
- *Uneven coverage.* Cats and very young pets are under-flagged relative to how often they wait long (Section 7).
- *Data scope and age.* Historical PetFinder.my (Malaysia) listings from the 2018–2019 competition; behaviour may differ today or on other platforms. Profiles may have been edited after posting and the data do not show when.
- *Single held-out split* for the final numbers (intervals from rescuer resampling partly address this); tuning grid edges (tree depth 8, forest leaf size 5) suggest slightly more complex models might score a little higher.
- *Privacy and fairness.* No personal data about adopters or rescuers are used; `RescuerID` is an anonymised identifier used only for splitting. The score should never be used to deny care or to rank animals' worth.

**Next steps.** (1) Run the pilot above; (2) add listing photos and description text, which the Kaggle data provide but this project did not use; (3) retest yearly or whenever monitoring reports INVESTIGATE; (4) if the pilot works, deploy the optional API so the list appears inside the coordinator's existing tools.

## 10. References

ASPCA. (2026). *U.S. animal shelter statistics* [2025 data from Shelter Animals Count]. https://www.aspca.org/helping-people-pets/shelter-intake-and-surrender/pet-statistics

ASPCA. (2026, February 4). *Shelter Animals Count releases 2025 annual data report, marking 10 years of national sheltering data* [Press release]. https://www.aspca.org/about-us/press-releases/shelter-animals-count-releases-2025-annual-data-report-marking-10-years

Bradley, J., & Rajendran, S. (2021). Increasing adoption rates at animal shelters: A two-phase approach to predict length of stay and optimal shelter allocation. *BMC Veterinary Research, 17*, 70. https://doi.org/10.1186/s12917-020-02728-2

Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32. https://doi.org/10.1023/A:1010933404324

Breiman, L., Friedman, J. H., Olshen, R. A., & Stone, C. J. (1984). *Classification and regression trees*. Wadsworth.

Kaggle. (2016). *Shelter animal outcomes* [Competition]. https://www.kaggle.com/competitions/shelter-animal-outcomes

Loh, W.-Y. (2014). Fifty years of classification and regression trees. *International Statistical Review, 82*(3), 329–348. https://pages.stat.wisc.edu/~loh/treeprogs/guide/LohISI14.pdf

Morgan, J. (2014). *Classification and regression tree analysis* (Technical Report No. 1). Boston University School of Public Health. https://www.bu.edu/sph/files/2014/05/MorganCART.pdf

Morgan, J. N., & Sonquist, J. A. (1963). Problems in the analysis of survey data, and a proposal. *Journal of the American Statistical Association, 58*(302), 415–434. https://doi.org/10.1080/01621459.1963.10500855

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., … Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html

PetFinder.my. (n.d.). *About PetFinder.my*. https://www.petfinder.my/about.htm

PetFinder.my. (n.d.). *Kaggle: Adoption prediction*. https://www.petfinder.my/Kaggle

PetFinder.my. (2018). *PetFinder.my adoption prediction* [Data set]. Kaggle. https://www.kaggle.com/competitions/petfinder-adoption-prediction

Quinlan, J. R. (1986). Induction of decision trees. *Machine Learning, 1*, 81–106. https://doi.org/10.1007/BF00116251

Vice. (2020). *Data science community rocked by pet adoption contest cheating scandal*. https://www.vice.com/en/article/kaggle-data-science-community-rocked-by-pet-adoption-contest-cheating-scandal

*Software:* Python 3.13, pandas, NumPy, scikit-learn 1.9.1, joblib 1.6.0, matplotlib. *Images:* all charts are generated by the project code; icons and diagrams were created for this project; no third-party images are used.

*Use of AI tools:* An AI assistant (Claude) was used to help design and restructure the code, draft documentation and figures, and translate the author's own Chinese wording into English. The author ran every step on their own machine, checked each result against the expected output, and reviewed and edited the text.

## Appendix A. Feedback and revision log

Instructor feedback received Nov 24, 2026 (P1: 14/20, P2: 28.5/30). Same content as `docs/feedback_revision_log.md`.

| Checkpoint · criterion (score) | Feedback | Revision | Evidence |
|---|---|---|---|
| P1 · Topic examples and infographic (0/5) | Required examples across the course topics and the cited one-page infographic were not located in the P1 HTML or the reviewed tree | Wrote one realistic example in my own words, and the decision it supports, for each of the six course topics (supervised, unsupervised, dimensionality reduction, NLP, sentiment, social media analytics); created a cited one-page infographic (origins timeline, practical use, value and risks, connection to the project); combined both into one PDF as the P1 package requires | `docs/p1_revision/p1_revision_topic_examples_and_infographic.pdf` (page 1 examples, page 2 infographic); sources in `docs/p1_revision/*.html`, rebuilt by `docs/build_docs.py`; report Section 4 and Figure 1 |
| P1 · Completeness (3/4) | Repository was provided later and a P1 checkpoint link was not located in the local submission | Created git tags for each checkpoint so each has a permanent, browsable link; listed them in the README | README → "Checkpoint history"; tags `p1-submission` (commit c9d7690, Nov 4 21:53), `p2-reviewed` (b6ce93d), `final-delivery` |
| P2 · Reproducible handoff (4.5/6) | README reload/training commands referred to `notebooks/P2/`, but the scripts were in `P2/`; correct and verify the commands from the repository root | Replaced the `P1/`/`P2/` folders with one `src/` package and four entry scripts that work from the repository root on Windows cmd; every README command was re-run from the root of a fresh clone; an automated test runs the reload in a fresh process | README → "Quick start"; `tests/test_project.py`; `docs/evidence/`; report Section 8 |
| P2 · Results (7/7) — next step proposed in P2 | Report proposed a staff-led pilot and a comparison with a simple rule at the same workload | Evaluated a fixed-capacity review list against a simple rule and random review; added capacity curve, bootstrap intervals, subgroup check and a pilot design with a safeguard | Report Table 1, Figures 3–4, Sections 7 and 9 |
| P1 plan carried forward (P2 P1-development 3/3) | P1 planned all structured features, Random Forest "if time allows", macro F1, confusion matrix and QWK | Implemented all; tuned with GroupKFold on training rescuers only; the P2 tree is reproduced exactly as a comparison | Report Sections 6–7; `outputs/metrics.json` |

Point-recovery request: P1 Topic examples and infographic (up to 5 points) and P1
Completeness (1 point); P2 Reproducible handoff (1.5 points), per the course policy that
recovery requires corrected evidence in the final work.

## Appendix B. Repository map and data dictionary

| Path | Purpose |
|---|---|
| `src/petfinder/` | Reusable package: `config`, `data`, `features`, `models`, `evaluation`, `scoring`, `monitoring`, `figures`, `service` |
| `src/train.py` | Split, tune, compare, evaluate, save artifact, figures and metrics |
| `src/load_and_test.py` | Fresh-process reload test (no Kaggle data needed) |
| `src/score_listings.py` | Product: ranked weekly review list |
| `src/monitor.py` | MLOps drift and quality check |
| `artifacts/` | `model.joblib`, `model_card.json`, `reference_profile.json` |
| `outputs/` | `metrics.json`, `model_comparison.csv`, `subgroup_check.csv`, `feature_importance.csv` |
| `notebooks/01_p1_initial_eda.ipynb` | P1 exploratory analysis (five EDA figures) |
| `api/`, `Dockerfile`, `tests/test_api.py` | FastAPI service, container and its tests |
| `docs/` | P1 revision PDFs, pipeline diagram, evidence screenshots, revision log, `build_docs.py` |

Input fields (Kaggle codes): Type 1 dog / 2 cat; Age in months; Breed1/Breed2 breed codes (`breed_labels.csv`, 307 = mixed breed); Gender 1 male / 2 female / 3 mixed group; Color1–3 colour codes; MaturitySize 1–4 small–extra large (0 not specified); FurLength 1–3 short–long (0 not specified); Vaccinated, Dewormed, Sterilized 1 yes / 2 no / 3 not sure; Health 1 healthy / 2 minor injury / 3 serious injury (0 not specified); Quantity animals in listing; Fee in Malaysian ringgit; State code (`state_labels.csv`); VideoAmt and PhotoAmt counts; Name and Description free text. Full dictionary: `data/README.md`.

## Appendix C. Evidence for the API, Docker and tests

Screenshots from the author's Windows machine (December 6, 2026). Full set and index: `docs/evidence/README.md`.

![Automated tests](../docs/evidence/01_pytest_12_passed.png){width=55%}

**Figure C1.** `python -m pytest -q` with the API extras installed: 12 passed (7 core tests and 5 API tests).

![API valid request](../docs/evidence/05_api_score_200.png){width=42%}

**Figure C2.** `POST /score` for fictional listing demo-03 returns score 0.6783, priority High and review now, the same result as the command-line tool.

![API invalid request](../docs/evidence/06_api_score_422.png){width=42%}

**Figure C3.** The same request with `Type: 9` is rejected with HTTP 422 and a readable message.

![Docker reload test](../docs/evidence/10_docker_load_and_test.png){width=60%}

**Figure C4.** Inside the Docker container, the saved model reloads and reproduces the recorded predictions (`RESULT: PASS`).

![Docker API](../docs/evidence/09_docker_run_health.png){width=60%}

**Figure C5.** The containerised API answers `GET /health` with HTTP 200.
