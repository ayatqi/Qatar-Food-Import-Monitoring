# Qatar Food Import Monitoring

**DSAI 5101: Principles of Data Science & Machine Learning · UDST · Fall 2026 · Group 3**
Ayat Al Khulaqi (60324670) · Maryam Alkhaldi (60322320) · Haleema Sadia (60328150)

Which food groups should Qatar watch first, and can machine learning forecast next month's imports?

## Roadmap: nine lifecycle stages in five notebooks
The project follows the course lifecycle (Lectures 02 and 11). This README and the slides follow the same order.

| Stages | Notebook | Main output |
|---|---|---|
| 1 Frame · 2 Acquire & understand · 3 Prepare | `01_frame_acquire_prepare.ipynb` | `data/processed/clean_rows_ch01_24.csv.gz` |
| 4 Explore | `02_explore.ipynb` | `data/processed/monthly_groups.csv`, `food_groups.csv`, `outputs/eda_summary.csv` |
| 5 Engineer features | `03_features.ipynb` | `data/processed/features.csv` |
| 6 Model · 7 Evaluate on validation | `04_model_validate.ipynb` | `outputs/experiment_log.csv`, `validation_results.csv`, `frozen_choice.json` |
| 7 Final test · 8 Deploy · 9 Monitor | `05_test_deploy_monitor.ipynb` | `outputs/test_results_2025.csv`, `watch_list.csv`, `forecast_2026_03.csv` |

## Stage 1: Frame
Qatar imports most of its food. If a food group comes mainly from one or two countries, a problem there can quickly reduce what reaches the market, as the 2017 blockade showed.

- **RQ1:** Which food groups need closer monitoring because they depend on few source countries, change a lot from month to month, or are hard to forecast?
- **RQ2:** Can machine learning forecast **next month's** imported weight (tonnes) per food group better than a simple seasonal baseline (same month last year)?
- **Success measure:** MAPE (mean absolute percentage error), so every food group counts equally. Success = beat the seasonal baseline; the honest bar = also beat the best simple rule (the 6-month mean).
- The results describe import patterns. They are not proof of shortages.

## Stages 2 and 3: Acquire and Prepare
Three files from the Qatar Open Data portal (Planning and Statistics Authority): monthly import records by HS product code and country of origin, with weight (kg) and value (QR).

| File in `data/raw/` | Period | Rows | Source |
|---|---|---|---|
| `qatar-imports-2014-2018.csv` | 2014-2018 | 644,486 | [Qatar Imports 2014-2018](https://www.data.gov.qa/explore/dataset/qatar-imports-2014-2018/) |
| `qatar-imports-2019-2024.csv` | 2019-2024 | 830,494 | [Qatar Imports 2019-2024](https://www.data.gov.qa/explore/dataset/qatar-imports-2019-2024-copy/) |
| `qatar-imports-2025-2026.csv` | Jan 2025 - Feb 2026 | 252,048 | [Qatar Imports 2025-2026](https://www.data.gov.qa/explore/dataset/qatar-imports-2025-2026/) |

Main cleaning steps (Notebook 01):
- Gave the three files the same column names and padded product codes that lost their leading zero (otherwise chapters 01-09 are lost).
- Removed the monthly "catch-all" rows and kept food chapters 01-24.
- Applied the same 50,000 QR reporting threshold to every year (the portal lowered it in 2024).
- Fixed suspected unit errors: a row priced below 1/50 of the product's typical price per kg, where the typical price comes from **earlier months only**. 208 rows were flagged: 207 weights were imputed and 1 row was removed.

## Stage 4: Explore
- **17 food groups** (HS chapters that are food for people and complete in every month; live animals limited to meat animals).
- **The blockade changed where food comes from:** the blockading countries' share fell from 32% to almost 0% in 2017.
- **Imports are lumpy:** groups with fewer records swing more (correlation −0.88); 31 of 33 unusual months come from the timing of large Cereals records.
- **Seasonality is weak** and often changed after 2017, so "same month last year" is a weak baseline; the 6- and 12-month means are stronger.
- **Concentration:** Sugar depends most on one country (72% from India in 2022-2024), then Meat (52% from Brazil). India's share of sugar fell from 87% to 38% after its export limits.

## Stage 5: Engineer features
Notebook 03 turns the monthly table into a **modelling table**: one row per food group per month, 17 groups × 134 months (Jan 2015 to Feb 2026) = 2,278 rows. 2014 is used only to build the first features, because the 12-month mean and "same month last year" need a year of history.

**How a row is built.** The row for month *t* holds that month's weight (the target) and features that use data **only up to month *t*−1**. Example: the row for March 2023 has March's weight as the target, `lag1` = February's weight and `mean6` = the mean of September 2022 to February 2023. "Forecasting next month" means: at the end of February, forecast March.

**Target: the log of the weight.** Weights are very skewed and the groups differ about 50 times in size. On a log scale a 10% change looks the same for Cereals as for Cocoa, so **one pooled model can learn from all 17 groups together**. The model predicts log(weight), and the forecast is turned back into tonnes before any error is measured.

**The 10 features.** Each one comes from a finding in Stage 4 (Explore):

| Feature | Meaning | Why (finding in Stage 4) |
|---|---|---|
| `log_lag1` | weight last month | the best simple rule for the 7 smoother groups |
| `log_mean6` | mean of the last 6 months | averages smooth out single large records |
| `log_mean12` | mean of the last 12 months | the best simple rule overall (24.5% MAPE in the EDA) |
| `log_lag12` | same month last year | the seasonal signal: weak alone, but useful together with the averages |
| `month_sin`, `month_cos` | month of the year as a point on a circle | seasonality is moderate; on a circle December sits next to January |
| `ramadan_share`, `ramadan_next` | share of this month and of next month that falls in Ramadan | imports rise before Ramadan for 12 of 17 groups; Ramadan moves about 11 days each year, so the month number cannot capture it |
| `fifa` | 1 in 2022, the World Cup year | imports were higher all of 2022 (build-up in Sep-Nov, dip in Jan-Mar 2023) |
| `blockade_last_month` | 1 if the blockade was in force last month | the level changed during the blockade; June 2017 (the surprise) is 0, July 2017 is 1 |

**Why four "memory" features and not many single lags?** The 6-month mean already contains months 2 and 3, smoothed; averages forecast better than single months because single months are lumpy; and fewer, smoother features suit short training windows. Lags 2 and 3 are still built, so Stage 6 can check that nothing is lost.

**The leakage rule: every feature must be known at the end of the month before.**
- Every lag and rolling mean is computed inside each group, with `shift(1)` **before** the rolling window, so a mean never includes the month it forecasts.
- The calendar, Ramadan and the World Cup dates were known years in advance, so `ramadan_next` may look one month ahead.
- Sudden events (the start of the blockade, COVID, export bans) are **not** features: nobody knew their dates in advance. Only the fair form "was it in force last month" is used.
- Checks: by hand for one group, then automatically for all groups: every lag (1, 2, 3 and 12 months) equals the row that many months above, and both rolling means (6 and 12 months) equal the mean of the rows above, never including the current row. Before saving, the table is checked for duplicates, a positive target, no missing or infinite features, and the same number of months in every group.

**What the features can and cannot tell the model** (correlations on 2015-2024 only):
- The four level features correlate 0.94 to 0.96 with the target, because big groups stay big; they also correlate 0.93 to 0.995 with each other, so Linear Regression weights should not be read one by one.
- With the **surprise** (this month above or below its 12-month mean), every feature correlates below 0.15. Most of next month's surprise is not predictable from the past, so we expected models to beat the weak seasonal baseline but gain only modestly over the strong simple rules.

**Kept only for comparison in Stage 6 (not used by the final models):** lags 2 and 3; group dummies; past price per tonne and past value (this month's value would give away the answer, since value = weight × price); six shipment-pattern ("lumpiness") features (5.3c: last month vs the 12-month mean, the last 3 months vs it, recent jumpiness, months since the last spike, the largest record's share and the number of records, all from earlier months); hindsight flags for the blockade and COVID periods; and the World Cup as build-up + dip instead of the whole year. In the feature check (Notebook 04, 6.7 and 6.7b) none of these gained more than noise for the main model (Random Forest), so the 10 features were kept.

## Stage 6: Model
- **Models:** seasonal baseline and simple rules, Linear Regression (Ridge), Decision Tree, Random Forest, Gradient Boosting and XGBoost. One pooled model for all 17 groups.
- **Validation:** walk-forward. Train on the W months before month *t*, forecast *t*, slide one month. The same 60 months (2020 to 2024) for every model and window.
- **Training window:** chosen from the planned windows (6 months, 1, 3, 5 years, all data): 5 years for LR and RF, 3 years for DT, GB and XGBoost. The in-between windows (2, 4, 6, 7 years) were a check only; 4 years is lower by just 0.1 points for RF and LR.
- **Tuning:** small grids per model; the differences were about 1 point or less (the tree up to 3 points).
- **Feature check (validation only):** removing or adding feature families; past price, past value, lags 2-3 and group dummies changed MAPE by 0.35 points or less. The shipment-pattern features gained the most (LR 22.08 → 21.61%, RF 21.62 → 21.35%), but a bootstrap of the 60 months shows the gain is larger than noise only for Linear Regression (+0.15 to +0.79 points); for Random Forest the range includes 0 (−0.11 to +0.65). So the 10 features were kept, and both price and lumpiness are documented as future work.

## Stage 7: Evaluate
All choices were frozen on validation (`outputs/frozen_choice.json`) before the 2025 test was scored once.

| Model | Validation MAPE (2020-2024) | Test MAPE (2025) |
|---|---|---|
| Seasonal baseline (same month last year) | 30.3% | 27.3% |
| Last month | 26.5% | 22.1% |
| Mean of last 6 months | 24.3% | 22.7% |
| Mean of last 12 months | 24.7% | 22.0% |
| Linear Regression (Ridge α=100, 5 years) | 22.1% | 19.6% |
| Decision Tree (depth 5, 3 years) | 23.9% | 23.0% |
| Gradient Boosting (learning rate 0.03, depth 3, 3 years) | 22.3% | 20.3% |
| XGBoost (learning rate 0.03, depth 3, λ = 1, 3 years) | 21.9% | 20.2% |
| **Random Forest (5 years), the chosen model** | **21.6%** | **18.2%** |

- **RQ2: yes.** Random Forest has a 33% smaller error than the seasonal baseline and beats it, and the 6-month mean, in all 12 test months. Bootstrap range of its gain over the seasonal baseline: 6.5 to 12.2 points.
- **The gain over the simple rules is modest** (about 4 points on the test). A forecast that already knows the following month is no better than the model; three jumpy groups (Cereals, Live meat animals, Sugar) carry 42% of the error, and part of it looks like product mix (value is much easier to forecast for Cereals and Sugar).
- The results hold with MAE, sMAPE and median error; on RMSE the simple averages are slightly safer.

## RQ1: Watch list
Monitoring Priority Score = average rank of supplier concentration (HHI, 2025), month-to-month variability (2023-2025) and forecast error (2025 test).

**Watch first:** Live meat animals, Sugar and confectionery, Cereals, Fats and oils, Prepared meat and fish. The top three stay on top under every weighting we tried. Meat is the most concentrated group (57% from Brazil in 2025) but steady and well forecast. India is the top supplier of four groups at once (Sugar, Cereals, Coffee and tea, Vegetables).

## Stages 8 and 9: Deploy and Monitor
- **Deployment:** a monthly batch report: next month's forecast per group with a likely range from the model's own validation errors, plus the watch list and a one-page memo for analysts. Example: Cereals for March 2026, about 37,800 t (likely range 19,000 to 96,500 t).
- **Monitoring (Jan to Feb 2026):** MAPE 14.2% and 14.0%, below the 6-month mean, so no retraining alert. Data checks are inside their normal ranges; one real supplier change (Somalia now supplies 43% of live meat animals).
- **Retraining policy:** refit every month on the frozen window; repeat the window and tuning check every January or after an alert.

## Conclusion and limitations
- **RQ1:** watch Live meat animals, Sugar and Cereals first; India is a shared single point of risk.
- **RQ2:** ML beats the seasonal baseline clearly (18.2% vs 27.3%) and the best simple rules modestly; most of what is left is the timing of single large records, which monthly group totals cannot predict.
- **Limits:** one test year (12 months); the validation months were reused for several choices; forecasts are slightly low on average (the log forecast gives the typical month); imports only (no local production or stocks); Eid al-Adha is not a feature.

## Comparison: v2 and v4
The project has two complete versions with the same data, cleaning, validation months and test year. v2 is in `../Qatar Import v2/`, v4 is this folder. Both are free of leakage: every feature is known at forecast time, unit errors are fixed with prices from earlier months only, all choices are made on 2020-2024, and 2025 is scored once with the frozen choice.

**What is different**

| | v2 | v4 |
|---|---|---|
| Features | 9: lags and means, month, blockade last month, COVID last month, World Cup year | 10: the same lags, means, month, blockade last month and World Cup year, plus Ramadan this month and next month (no COVID flag) |
| Models | Seasonal and simple rules, LR, Decision Tree, RF, Gradient Boosting (scikit-learn, Huber loss), XGBoost | The same, plus the 12-month mean; Gradient Boosting is the histogram version |
| Windows | 6 months, 1, 3, 5 years, all data | The same planned grid, plus 2, 4, 6 and 7 years as a check only |
| Main model (frozen on validation) | Random Forest, 3 years, depth 6, leaf 1 | Random Forest, 5 years, no depth limit, leaf 5 |
| Extra analyses | none | feature check with price, value, lags 2-3 and group dummies; "why is the gap small" (7.3c); value as a second view (7.3d) |

**Results (MAPE)**

| Model | v2 validation | v4 validation | v2 test 2025 | v4 test 2025 |
|---|---|---|---|---|
| Seasonal baseline | 30.3% | 30.3% | 27.3% | 27.3% |
| Last month | 26.5% | 26.5% | 22.1% | 22.1% |
| Mean of last 6 months | 24.3% | 24.3% | 22.7% | 22.7% |
| Mean of last 12 months | not run | 24.7% | not run | 21.9% |
| Linear Regression | 21.8% | 22.1% | 19.5% | 19.6% |
| Decision Tree | 23.9% | 23.9% | 23.0% | 23.0% |
| Gradient Boosting | 22.0% | 22.3% | 20.7% | 20.3% |
| XGBoost | 22.0% | 21.9% | **18.5%** | 20.2% |
| **Random Forest (main model)** | **21.7%** | **21.6%** | **19.6%** | **18.2%** |

| Main model (Random Forest) | v2 | v4 |
|---|---|---|
| Gain over the seasonal baseline, 2025 | 7.7 points (bootstrap range 4.8 to 11.2) | 9.1 points (6.5 to 12.2) |
| Test months better than the seasonal baseline / the 6-month mean | 12 / 9 of 12 | 12 / 12 of 12 |
| Monitoring, Jan / Feb 2026 | 15.1% / 12.5% | 14.2% / 14.0% |
| Cereals forecast for March 2026 | about 46,900 t | about 37,800 t |
| Watch first (RQ1) | Live meat animals, Sugar, Cereals, Fats and oils, Prepared meat and fish | the same five |

**What the comparison shows**
- **Validation is practically the same.** Every model run in both versions is within 0.35 points (Random Forest 21.7% vs 21.6%). The Ramadan features in v4 and the COVID flag in v2 change little on 2020-2024.
- **On the 2025 test the v4 main model is better** (18.2% vs 19.6%) and beats the 6-month mean in all 12 months. The bootstrap ranges overlap, so the 1.4-point gap is possibly the luck of 12 months, not a proven improvement. The longer 5-year window and the Ramadan features may help in 2025, but neither was tested on its own.
- **In v2 XGBoost had the lowest test error (18.5%)** but it was not the main model, because Random Forest was lower on validation. Picking XGBoost after seeing 2025 would be choosing on the test.
- **The answers to the research questions do not change.** RQ2: in both versions every ML model except the single Decision Tree beats the seasonal baseline by about 7 to 9 points and the best simple rule by about 1.5 to 4 points. RQ1: the same five groups are on the watch list.
- **The Decision Tree is identical** in both versions (depth 5, 3 years; 23.9% validation, 23.0% test): it uses almost only the 12-month mean and last month, which the two versions share.
- **The simple rules are identical** in both versions, because the data and cleaning are the same; only the models and features differ.

## Team contributions
| Member | Contribution |
|---|---|
| **Ayat Al Khulaqi** | **Decision Tree and Random Forest** (Notebook 04, 6.3a and 6.3b) |
| **Maryam Alkhaldi** | **Seasonal baseline, simple rules and Linear Regression** (Notebook 04, 6.1 and 6.2) |
| **Haleema Sadia** | **Gradient Boosting and XGBoost** (Notebook 04, 6.4a and 6.4b) |
| Shared | **Loading, cleaning, food-group choice and EDA:** Ayat built the first version; Maryam extended and refined it and combined both versions into the final notebooks. Also framing, features, the training-window experiment, evaluation, watch list, deployment and monitoring |

## Setup and how to run
```
Qatar_Import_v4/
├── data/raw/          the three portal files (included)
├── data/processed/    built by Notebooks 01-03
├── notebooks/         01 to 05, run in order
├── outputs/           results tables and frozen_choice.json
├── figures/           charts saved by the notebooks
├── src/helpers.py     metrics, walk-forward loop, chart style
└── requirements.txt
```

1. Python 3.13 or newer (tested with 3.14). Install the packages:
   ```bash
   pip install -r requirements.txt
   ```
2. Open the notebooks in Jupyter or VS Code (`ipykernel` is in the requirements) and run them in order: **01 → 02 → 03 → 04 → 05**. Each notebook reads the files the one before it saved.
3. Run time: 01 and 02 about 1 minute each, 03 a few seconds, 04 about 30 to 40 minutes (9 windows, tuning, XGBoost), 05 about 1 to 3 minutes.

- Random seeds are fixed (`SEED = 42` in `src/helpers.py`), so every run gives the same numbers.
- XGBoost is part of the requirements (the report compares it); if it is missing, Notebooks 04 and 05 skip it instead of failing. It runs on one thread, so its results are the same on every computer.
- Every model choice in Notebook 04 uses data up to December 2024 only; Notebook 05 reads every choice from `outputs/frozen_choice.json` and scores 2025 once.

## Use of generative AI
As required by the course brief, we acknowledge that we used **Claude (Anthropic)**, a generative AI assistant, during this project. We used it to:
- review our code and notebooks for errors, leakage risks and unclear wording
- suggest and draft code for checks, charts and experiments (for example the in-between training windows, the value check and the "why is the gap small" analysis)
- help restructure and edit the markdown explanations, the report draft and the slides

Every analysis was run by us, and all results, decisions and interpretations were checked by the group against the outputs. The group is responsible for the content.
