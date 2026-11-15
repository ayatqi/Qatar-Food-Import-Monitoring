# Qatar Food Import Monitoring

DSAI 5101 Principles of Data Science and Machine Learning, Fall 2026.
Team: Ayat Al Khulaqi, Maryam Alkhaldi, Haleema Sadia.

Qatar imports most of its food. If a food group comes mainly from one or two countries, a problem there can quickly reduce what reaches the market, as the 2017 blockade showed. We analyse Qatar's monthly food imports (January 2014 to February 2026) to answer two questions:

- **RQ1:** Which food groups need closer monitoring because they depend on few source countries, change a lot from month to month, or are hard to forecast?
- **RQ2:** Can machine learning forecast next month's imported weight better than a simple seasonal baseline?

The results describe import patterns. They are not proof of shortages.

## Data

Three files from the State of Qatar Open Data portal (accessed 31 October 2026):

| File | Period | Rows | Link |
|---|---|---|---|
| `dataset/raw/qatar_imports_2014_2018.csv` | 2014-2018 | 644,486 | [Qatar Imports 2014-2018](https://www.data.gov.qa/explore/dataset/qatar-imports-2014-2018/) |
| `dataset/raw/qatar_imports_2019_2024.csv` | 2019-2024 | 830,494 | [Qatar Imports 2019-2024](https://www.data.gov.qa/explore/dataset/qatar-imports-2019-2024-copy/) |
| `dataset/raw/qatar_imports_2025_2026.csv` | Jan 2025 - Feb 2026 | 252,048 | [Qatar Imports 2025-2026](https://www.data.gov.qa/explore/dataset/qatar-imports-2025-2026/) |

Each row is one product, origin country and month, with 9 variables: year, quarter, month, product code, description, country of origin, quantity, weight (kg) and value (QR). The raw files are kept untouched. All cleaning is done in the notebook.

## Data cleaning (notebook Section 2)

| Issue | What we did | Why |
|---|---|---|
| The 2025-2026 file uses different column names | Renamed 3 columns before combining | Otherwise weight, value and code end up in different columns |
| Product codes lost their leading zero (42,908 in 2014-2018, 19,673 in 2025-2026) | Padded the codes with zeros, after checking they match real codes | Otherwise chapters 01-09 (meat, fish, dairy, vegetables, fruit) are lost |
| One monthly summary row for small items, with no product or country (146 rows) | Removed | Cannot be assigned to a food group or country; under 0.7% of weight |
| Reporting threshold fell from 50,000 to 20,000 QR in 2024 | Applied the 50,000 QR rule to all years (21,012 rows removed) | Otherwise 2024+ has 29% more food rows (1.6% more weight) for a reporting reason only |
| Country names spelled in different ways (e.g. Ukraine / Ukrania, Burma / Myanmar, Hongkong / Hong Kong) and labels that are not a country | 18 fixes in a mapping table (189 to 176 names); non-country labels set to "Unknown" | One country = one name |
| Codes have 8 digits until 2024 and 12 digits from 2025 | Grouped by HS chapter (first 2 digits) | The chapter is the same in both; at least 99.3% of each group's 2025 weight is in codes already used in 2023-2024 |
| Which products are food? | Kept 18 HS chapters of food for people; left out 05 (inedible), 12 (fodder) and 23 (animal feed); in chapter 01 kept only meat animals | Focus on food for people |
| Zero weight | Removed 1 food row | Weight is the target |
| Descriptions in Arabic (12,939 rows) or "#NAME?" (15,251 rows) | Kept | We group by code, not by text |

No missing values and no duplicate rows were found.

## Data preparation (notebook Section 3)

- Aggregated the 237,702 clean food rows to **one row per food group and month**.
- Dropped **Plant extracts and gums**: it has an empty month (July 2017) and under 0.1% of food weight. This leaves **17 food groups x 146 months = 2,482 rows**, with no gaps.
- Built a second table with **one row per food group, country and month** (71,494 rows, 146 supplier countries) for the concentration measures.
- January-February 2026 is a partial year. It is kept only as a final check.

## What we found in the data (notebook Section 4)

1. **The blockade changed the sources more than the totals.** Saudi Arabia, the UAE, Bahrain and Egypt supplied about 30% of food by weight before 2017, 0.3% in 2018 and 0% in 2019-2021. Iran, India, Russia and Turkey replaced them within months. Total food weight in June-December 2017 was only 4.4% lower than a year before. By 2025 the four countries were back to 15.4%.
2. **Groups differ a lot in size and trend.** The median month ranges from about 950 t (cocoa) to 46,000 t (cereals), 49 times larger. Trends range from -13% per year (beverages) to +7% per year (fruits).
3. **Seasonality is moderate.** Many groups are high in March-April and low in June-August.
4. **Recent months carry most of the information.** The autocorrelation is strongest at lags 1-3 and at lag 12.
5. **One-off shocks:** COVID-19 (-13% in April-December 2020) and the World Cup (+15.5% in November-December 2022; sugar +118%).
6. **The seasonal naive forecast is weak.** "Same month last year" was worse than "same as last month" in 16 of 17 groups, so we added two stronger baselines.

**First answer to RQ1 (monitoring list).** Based on supplier concentration (HHI, 2023-2025), volatility and forecast difficulty:

| Level | Food groups |
|---|---|
| Watch first | Live meat animals, Cereals, Sugar and confectionery, Milling products and flour, Fats and oils, Prepared meat and fish |
| Watch | Meat (Brazil 53%), Coffee, tea and spices (India 30%) |
| Routine | the other 9 groups, including Vegetables and Fruits and nuts |

Sugar is the most concentrated group (India supplies 60%). Cereals is the largest group (27.7% of food weight) and one of the most volatile.

## Modelling setup (notebook Section 5)

- **Target:** the log of next month's weight minus the log of the group's average over the last 12 months. Predictions are converted back to kg for scoring.
- **Features:** 27 core features (lags 1, 2, 3 and 12, rolling mean and std, month, group one-hot) and 9 extra ones (lag 13, Ramadan, Eid al-Adha, World Cup, price, concentration). A test confirms that no feature uses future data.
- **One model for all 17 groups** (1,615 training rows instead of 95 per group).
- **Split:** train Feb 2015 - Dec 2022, validation 2023-2024, test 2025.
- **Second evaluation:** rolling origin, test years 2019-2025, each trained on all earlier years.
- **Baselines:** seasonal naive (same month last year), naive (last month) and 12-month average.
- **Metrics:** MAE and RMSE in tonnes, sMAPE and MASE averaged over the groups.
- **Model selection:** lowest mean MASE on the validation years.

## Results

All models use the same target, features, splits and evaluation function (Section 5). Settings are chosen on the **validation years 2023-2024**. The **rolling origin** (2019-2024) is the second evaluation: each year is forecast by a model trained on all earlier years. The **test year 2025 is still sealed**. MAE and RMSE are in tonnes (t). sMAPE and MASE are averaged over the 17 groups, so every group counts equally. Lower is better for all four.

### Baselines (Maryam)

| Baseline | Forecast for next month | Validation MAE (t) | RMSE (t) | sMAPE (%) | MASE | Rolling sMAPE (%) |
|---|---|---|---|---|---|---|
| Seasonal naive (proposal) | same month last year | 3,083 | 8,703 | 27.4 | 1.12 | 26.7 |
| Naive | last month | 2,838 | 8,148 | 22.0 | 0.88 | 22.9 |
| 12-month average | average of the last 12 months | 2,512 | 6,547 | 20.8 | 0.84 | 21.0 |

- The **seasonal naive is the weakest baseline**. It is worse than its own training error in 11 of 17 groups, and worst for the bulk groups (Cereals, Sugar, Live meat animals), where single large shipments make "same month last year" unreliable.
- The **12-month average is the strongest baseline**, so it is the real bar for the models. A model only counts as useful if it beats all three.

### Linear Regression (Maryam)

**Version chosen on the validation years:**

| Version | Validation sMAPE | Validation MAE (t) | Decision |
|---|---|---|---|
| **Linear Regression, 27 core features** | **19.54%** | **2,429** | **kept** |
| Linear Regression, all 36 features | 19.88% | 2,494 | not kept: the extra features made it worse |
| Ridge, core features (alpha = 100) | 19.48% | 2,428 | not kept: only 0.06 points better, so the simpler model is kept |

**Validation 2023-2024:** MAE 2,429 t, RMSE 6,731 t, sMAPE 19.5%, MASE 0.79. That is 3.3% lower MAE than the 12-month average, 14.4% lower than naive and 21.2% lower than seasonal naive. But **RMSE is 2.8% higher** than the 12-month average.

**Rolling origin (sMAPE %):**

| Test year | Seasonal naive | Naive | 12-month average | Linear Regression |
|---|---|---|---|---|
| 2019 | 24.5 | 21.8 | 20.6 | **17.2** |
| 2020 | 22.8 | 21.8 | 18.7 | **17.7** |
| 2021 | 25.4 | 26.0 | 22.6 | **22.2** |
| 2022 | 32.5 | 23.9 | **22.5** | 22.7 |
| 2023 | 27.7 | 22.5 | 23.5 | **21.4** |
| 2024 | 27.1 | 21.5 | 18.2 | **17.9** |
| **Mean** | 26.7 | 22.9 | 21.0 | **19.9** |

- Beats the 12-month average in **5 of 6 years** (not 2022, the World Cup year) and the other two baselines in all 6. It wins **46 of 72 months (64%)**.
- Mean MAE 2,513 t vs 2,579 t for the 12-month average, but RMSE is again higher (7,228 t vs 6,867 t).
- **Coefficients:** `lag1` (+0.043) and `lag12` (+0.041) are the largest, so the forecast moves about 4% per standard deviation. All effects are small. The forecast is mostly "the recent level" with small corrections.
- **Per group:** better than the 12-month average in **15 of 17 groups**. It is not better for Sugar and Fruits and nuts. The higher RMSE comes mainly from **Cereals** (about 970 t higher).
- **By type of month:** the biggest gain is in the **month before Ramadan** (sMAPE 19.4% vs 24.0%) and the Ramadan month (21.6% vs 25.4%). It is worse in the World Cup months (23.1% vs 21.6%).
- **Random-month check** (professor's feedback; 15% of months held out at random, 5 seeds): the ranking is the same as in the main split and the rolling origin (Linear Regression 1st, 12-month average 2nd, naive 3rd, seasonal naive 4th). The sMAPE values are similar (19.5%, 19.9% and 20.4%).

### Decision Tree and Random Forest (Ayat)

**Tuning on the validation years:**

| | Decision Tree | Random Forest |
|---|---|---|
| Settings tried | 80 (max_depth 2-10 or none x min_samples_leaf 5-80 x core/all features) | 120 (max_depth 4-12 or none x min_samples_leaf 1-20 x max_features 0.33-1.0 x core/all; 300 trees) |
| Chosen settings | max_depth 3, min_samples_leaf 40 | 300 trees, max_depth 12, max_features 0.5, min_samples_leaf 5 |
| Features | core (27) | core (27) |
| Settings within 1% of the best | 6 | 9 |
| Core vs all features (validation MASE) | 0.775 vs 0.779 | 0.740 vs 0.751 |

Deep trees with small leaves overfit: with no depth limit and leaves of 5 rows, the validation MASE rises to 0.93, which is worse than the 12-month average. Large leaves (40-80 rows) keep the tree stable.

**Validation 2023-2024:**

| Model | MAE (t) | RMSE (t) | sMAPE (%) | MASE | MAE vs 12-month avg | MAE vs naive | MAE vs seasonal naive | RMSE vs 12-month avg |
|---|---|---|---|---|---|---|---|---|
| Decision Tree | 2,336 | 6,170 | 19.2 | 0.78 | -7.0% | -17.7% | -24.2% | -5.8% |
| **Random Forest** | **2,263** | 6,330 | **18.6** | **0.74** | **-9.9%** | **-20.3%** | **-26.6%** | -3.3% |

- On the validation years **both models beat all three baselines on all four metrics**, including RMSE.
- **Per group (sMAPE vs the 12-month average):** the Random Forest is better in **14 of 17 groups** and the Decision Tree in 11. The Random Forest is worse for Fats and oils, Cocoa and chocolate, and Coffee, tea and spices.
- Compared with the **best baseline of each group** (a harder test), the Random Forest is better in 12 of 17 groups. The largest gains are Prepared meat and fish (14%), Meat (11%), Milling products (8%) and Cereals (7%). It is worse for Vegetables (-33%, where the seasonal naive works best) and Cocoa (-20%).

**Rolling origin (MASE / sMAPE %):**

| Test year | 12-month average | Decision Tree | Random Forest |
|---|---|---|---|
| 2019 | 0.83 / 20.6 | 0.77 / 19.1 | **0.71 / 18.1** |
| 2020 (COVID-19) | **0.67 / 18.7** | 0.73 / 19.8 | 0.71 / 19.4 |
| 2021 | 0.72 / 22.6 | 0.71 / 22.1 | **0.69 / 21.4** |
| 2022 (World Cup) | 0.94 / 22.5 | 0.94 / 22.8 | **0.92 / 22.4** |
| 2023 | 0.93 / 23.5 | 0.85 / 21.6 | **0.79 / 20.2** |
| 2024 | 0.75 / 18.2 | 0.78 / 19.0 | **0.72 / 17.7** |
| **Mean** | 0.81 / 21.0 | 0.80 / 20.7 | **0.76 / 19.9** |

- The **Random Forest** beats the 12-month average in **5 of 6 years**, including 3 of the 4 years not used for tuning (2019, 2021, 2022). It loses only in 2020: imports dropped suddenly and recovered, and the model followed the drop. It wins **50 of 72 months (69%)**.
- The **Decision Tree** is about as good as the 12-month average over the six years (mean MASE 0.80 vs 0.81). It wins 39 of 72 months.
- Mean MAE: Random Forest 2,474 t, Decision Tree 2,568 t, 12-month average 2,579 t. But **mean RMSE is higher than the 12-month average for both models** (7,226 t and 7,299 t vs 6,867 t). As for Linear Regression, the large misses (mostly Cereals) are not reduced in every year.

**What the models learned:**

- **Decision Tree (7 rules):** a month far below the recent level (about 50% or more) is followed by more low months (about 32% below). March-May is about 12% above the level. Very unsettled groups (high 12-month variation) tend to fall back (about 26% below).
- **Random Forest (permutation importance):** last month's value (`lag1`) matters most. Shuffling it raises the validation MASE from 0.74 to about 0.85. Next come the 3-month average, `lag2` and `lag12`. The food-group columns matter very little, so the forest uses mostly the same rules for every group.
- The extra features (Ramadan, Eid, World Cup, price, concentration) did **not** help either model.

### Gradient Boosting and XGBoost (Haleema)

_To be added._

### Comparison so far

| Model | Validation MAE (t) | Validation RMSE (t) | Validation sMAPE (%) | Validation MASE | Rolling sMAPE (%) | Rolling MASE | Years better than 12-month avg (sMAPE) | Months better than 12-month avg | Member |
|---|---|---|---|---|---|---|---|---|---|
| Seasonal naive | 3,083 | 8,703 | 27.4 | 1.12 | 26.7 | 1.02 | - | - | Maryam & Ayat |
| Naive | 2,838 | 8,148 | 22.0 | 0.88 | 22.9 | 0.86 | - | - | Maryam & Ayat |
| 12-month average | 2,512 | 6,547 | 20.8 | 0.84 | 21.0 | 0.81 | - | - | Maryam & Ayat|
| Linear Regression | 2,429 | 6,731 | 19.5 | 0.79 | **19.9** | 0.76 | 5 of 6 | 46 of 72 | Maryam |
| Decision Tree | 2,336 | **6,170** | 19.2 | 0.78 | 20.7 | 0.80 | 3 of 6 | 39 of 72 | Ayat |
| **Random Forest** | **2,263** | 6,330 | **18.6** | **0.74** | **19.9** | **0.76** | 5 of 6 | **50 of 72** | Ayat |
| Gradient Boosting | _to add_ | | | | | | | | Haleema |
| XGBoost | _to add_ | | | | | | | | Haleema |

**What this means so far (before the 2025 test):**

- All three models beat the three baselines on the typical month (MAE, sMAPE, MASE).
- On the validation years the **Random Forest** is the best model: its MAE is 9.9% below the 12-month average (Decision Tree 7.0%, Linear Regression 3.3%). Only the two tree models also have a lower RMSE there.
- Over the rolling years 2019-2024, the **Random Forest and Linear Regression are almost equal** (sMAPE 19.9% for both). The Random Forest wins slightly more months (50 vs 46 of 72).
- **No model reduces the largest misses in every year.** Over the rolling years, the RMSE of all three models is higher than the 12-month average, mainly because of Cereals, which arrive in a few very large shipments.
- So the gain from machine learning is **real but modest**, about 3-10% lower MAE than the strongest simple baseline.

### Final test on 2025 (Section 7)

_To be added after all models are tuned. The test year is used once, at the end._

## How to run

```bash
pip install -r requirements.txt
jupyter notebook qataImports-draft.ipynb
```

Run all cells from top to bottom (about 4 minutes). The random seed is fixed (`SEED = 42`). To rebuild the report figures after running the notebook:

```bash
python report/make_report_figures.py
```

## Folder structure

```
dataset/
  raw/          the three original files (not modified)
  combined/     files written by the notebook
    qatar_imports_combined.csv   all rows combined (not in git, rebuilt by the notebook)
    qatar_imports_cleaned.csv    product rows, country names fixed (not in git, rebuilt by the notebook)
    food_products.csv            cleaned food rows used for the analysis
  mappings/
    country_mapping.csv          spelling variants -> standard country name
    food_groups.csv              HS chapter -> food group
  prepared/                      written by Sections 3-6 of the notebook
    group_month.csv              one row per food group and month (17 groups x 146 months)
    group_country_month.csv      one row per food group, country and month
    watch_list_eda.csv           first monitoring ranking (Section 4.10)
    features.csv                 shared feature table: target, features, split (Section 5)
    val_predictions_dt_rf.csv    validation predictions of the Decision Tree and Random Forest (Section 6.2)
figures/                         notebook figures (EDA: 1-7, features: 8, models: 9-12)
qataImports-draft.ipynb          main notebook
requirements.txt
```
