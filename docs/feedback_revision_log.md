# Feedback and revision log

Instructor feedback received Nov 24, 2026 (P1: 14/20, P2: 28.5/30). Each row maps the
feedback to the revision and to where the evidence appears.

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
