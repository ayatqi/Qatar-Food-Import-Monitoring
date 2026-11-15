# Qatar Food Import Monitoring

DSAI 5101 Principles of Data Science and Machine Learning, Fall 2026 (UDST).
Team (Group 3): Ayat Al Khulaqi, Maryam Alkhaldi, Haleema Sadia.

We analyse Qatar's monthly food imports (January 2014 to February 2026) to answer two questions:

- **RQ1 (monitoring):** Which food groups need closer monitoring because they depend on few source countries, change a lot from month to month, or are hard to forecast?
- **RQ2 (forecasting):** Can machine learning forecast next month's imported weight of each food group better than simple baselines?

The main notebook is **`qataImports-draft4.ipynb`**.

## Data

Three files from the State of Qatar Open Data portal:

| File | Period | Rows | Source |
|---|---|---|---|
| `dataset/raw/qatar_imports_2014_2018.csv` | 2014-2018 | 644,486 | [Qatar Imports 2014-2018](https://www.data.gov.qa/explore/dataset/qatar-imports-2014-2018/) |
| `dataset/raw/qatar_imports_2019_2024.csv` | 2019-2024 | 830,494 | [Qatar Imports 2019-2024](https://www.data.gov.qa/explore/dataset/qatar-imports-2019-2024-copy/information/) |
| `dataset/raw/qatar_imports_2025_2026.csv` | Jan 2025 - Feb 2026 | 252,048 | [Qatar Imports 2025-2026](https://www.data.gov.qa/explore/dataset/qatar-imports-2025-2026/) |

Access date: *to be added*.

The raw files are never changed. All cleaning happens in the notebook.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook qataImports-draft4.ipynb
```

Run all cells from top to bottom (about 2 minutes). The random seed is fixed (`SEED = 42`).

- The 2025 **test year is sealed**. It is scored once, at the end, by setting `RUN_TEST = True` in the first code cell of Section 6.2.
- Two large intermediate files in `dataset/combined/` are not in git (over GitHub's 100 MB limit). The notebook rebuilds them.

## What the notebook does

| Section | Content |
|---|---|
| 1. Frame the question | Problem, RQ1 and RQ2, users and decision |
| 2. Acquire and understand the data | Load and combine the three files; fix product codes, "small items" summary rows, the 50,000 QR reporting rule, zero weights and country names (2.13, 2.13b) |
| 3. Prepare the data | 17 food groups by HS chapter; group-month and group-country-month tables |
| 4. Explore the data | Trends, the 2017 blockade, size, seasonality and its change after 2017 (4.5b), autocorrelation, supplier concentration, shared suppliers across groups (4.7b), supplier stability (4.7c), value vs weight (4.7d), volatility and shipment size (4.8b), co-movement (4.8c), baselines, first watch list |
| 5. Features and evaluation | Target relative to the last 12-month average, 36 features, leakage test, train / validation / test split, `evaluate()` with MAE, RMSE, sMAPE and MASE, rolling-origin tests, where the baselines fail (5.8b) |
| 6. Model | Why each model (6.1); baselines (6.2) and Linear Regression (6.3); random-month check (6.4); final test on 2025 (6.5); summary (6.6) |
| End | EDA findings summary, model results so far, and where each point of the proposal feedback is answered |

### Evaluation setup

| Split | Target months | Rows | Use |
|---|---|---|---|
| Train | Feb 2015 - Dec 2022 | 1,615 | fit the models |
| Validation | Jan 2023 - Dec 2024 | 408 | choose features and settings |
| Test | Jan 2025 - Dec 2025 | 204 | final score, used once |

Two extra checks: **rolling-origin** tests (train on all earlier years, test each year 2019-2024) and a **random-month** check (15% of months held out at random, 5 seeds), as suggested in the proposal feedback.

## Results so far

**RQ1.** The groups to watch first are Live meat animals, Cereals, Sugar and confectionery, Milling products and flour, Fats and oils, and Prepared meat and fish. Meat (Brazil 53%) and Sugar (India 60%) are the most concentrated. India is a shared risk: it supplies 25% or more of Sugar, Cereals and Coffee, tea and spices (about 31% of food weight).

**RQ2** (validation years 2023-2024; the 2025 test is still sealed):

| Model | sMAPE | MAE (t) | RMSE (t) | Rolling 2019-2024 sMAPE |
|---|---|---|---|---|
| Seasonal naive (same month last year) | 27.4% | 3,083 | 8,703 | 26.7% |
| Naive (last month) | 22.0% | 2,838 | 8,148 | 22.9% |
| 12-month average | 20.8% | 2,512 | 6,547 | 21.0% |
| **Linear Regression** (27 core features) | **19.5%** | **2,429** | 6,731 | **19.9%** |
| Decision Tree, Random Forest | to do | | | |
| Gradient Boosting, XGBoost | to do | | | |

Linear Regression beats all baselines on the typical month (best before Ramadan) and keeps the same ranking in the rolling and random-month checks. Its RMSE is slightly higher than the 12-month average because of a few large misses in Cereals, so it does not fully beat that baseline by the proposal's rule (lower MAE **and** RMSE).

## Team roles

| Member | Part |
|---|---|
| All | Data preparation, EDA, features, evaluation setup, report and presentation |
| Ayat Al Khulaqi | Decision Tree and Random Forest |
| Maryam Alkhaldi | Baselines and Linear Regression (6.2-6.6) |
| Haleema Sadia | Gradient Boosting and XGBoost |

## Folder structure

```
dataset/
  raw/                              the three original files (not modified)
  combined/                         written by the notebook
    qatar_imports_combined.csv      all rows combined (not in git, rebuilt by the notebook)
    qatar_imports_cleaned.csv       product rows, country names fixed (not in git, rebuilt by the notebook)
    food_products.csv               cleaned food rows used for the analysis
  mappings/
    country_mapping.csv             spelling variants -> standard country name
    food_groups.csv                 HS chapter -> food group
  prepared/                         written by Sections 3-6
    group_month.csv                 one row per food group and month (17 groups x 146 months)
    group_country_month.csv         one row per food group, country and month
    watch_list_eda.csv              first monitoring ranking (4.10)
    features.csv                    feature table for all models (Section 5)
    validation_predictions_maryam.csv   baselines and Linear Regression, validation years (6.5)
    rolling_predictions_maryam.csv      baselines and Linear Regression, rolling years 2019-2024 (6.5)
figures/                            figures for the report and slides (numbered by section)
qataImports-draft4.ipynb            main notebook (final version)
qataImports-draft.ipynb             earlier drafts (draft, draft2, draft3), kept for reference
requirements.txt
```
