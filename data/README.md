# Data: source, access and dictionary

## Source and licence
PetFinder.my. (2018). *PetFinder.my Adoption Prediction* [Data set]. Kaggle.
https://www.kaggle.com/competitions/petfinder-adoption-prediction/data

The data may only be used under the Kaggle competition rules, so the CSV files
are **not** included in this repository (`data/raw/` is git-ignored).

## How to get the files
1. Sign in to Kaggle, open the link above and accept the competition rules if asked.
2. Download and extract the data.
3. Copy these files directly into `data/raw/` (not into a sub-folder):

| File | Needed for |
|---|---|
| `train.csv` | `src/train.py`, `src/monitor.py --demo`, the P1 notebook |
| `breed_labels.csv`, `color_labels.csv`, `state_labels.csv` | P1 notebook only |

Check: `train.csv` has 14,993 rows and 24 columns.

## Without Kaggle access
`data/sample/example_listings.csv` holds **8 fictional listings written by the
author** (not copied from Kaggle). They are enough to run `src/load_and_test.py`,
`src/score_listings.py` and the automated tests.

## One row = one adoption listing
| Column | Meaning | Used by final model |
|---|---|---|
| Type | 1 = dog, 2 = cat | yes |
| Name | Pet name (may be empty or "No Name Yet") | via `HasName` |
| Age | Age in months when listed | yes |
| Breed1, Breed2 | Breed codes (`breed_labels.csv`; 307 = Mixed Breed; Breed2 = 0 if none) | yes (+ `IsMixedBreed`) |
| Gender | 1 male, 2 female, 3 mixed (group listing) | yes |
| Color1, Color2, Color3 | Colour codes (`color_labels.csv`; 0 = none) | yes |
| MaturitySize | 1 small, 2 medium, 3 large, 4 extra large, 0 not specified | yes |
| FurLength | 1 short, 2 medium, 3 long, 0 not specified | yes |
| Vaccinated, Dewormed, Sterilized | 1 yes, 2 no, 3 not sure | yes |
| Health | 1 healthy, 2 minor injury, 3 serious injury, 0 not specified | yes |
| Quantity | Number of animals in the listing | yes |
| Fee | Adoption fee in Malaysian ringgit (0 = free) | yes |
| State | Malaysian state code (`state_labels.csv`) | yes |
| RescuerID | Anonymised rescuer ID | **split only** (never a model input) |
| VideoAmt, PhotoAmt | Number of videos / photos | yes |
| Description | Free-text profile | via `DescriptionWords` |
| PetID | Listing ID | no |
| AdoptionSpeed | **Target**: 0 same day, 1 = 1–7 days, 2 = 8–30 days, 3 = 31–90 days, 4 = no adoption after 100 days | target |

## Limitations
Historical Malaysian listings (competition released Dec 2018); profiles may have
been edited after posting; no adopter or interaction data; 1,265 missing names and
13 missing descriptions; a few very high ages (up to 255 months) kept as recorded.