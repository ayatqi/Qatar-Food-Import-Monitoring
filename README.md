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
| 5 country names spelled in two ways | Merged with a mapping table (189 to 184 names) | One country = one name |
| Codes have 8 digits until 2024 and 12 digits from 2025 | Grouped by HS chapter (first 2 digits) | The chapter is the same in both; at least 99.3% of each group's 2025 weight is in codes already used in 2023-2024 |
| Which products are food? | Kept 18 HS chapters of food for people; left out 05 (inedible), 12 (fodder) and 23 (animal feed); in chapter 01 kept only meat animals | Focus on food for people |
| Zero weight | Removed 1 food row | Weight is the target |
| Descriptions in Arabic (12,939 rows) or "#NAME?" (15,251 rows) | Kept | We group by code, not by text |

No missing values and no duplicate rows were found.

## Data preparation (notebook Section 3)

- Aggregated the 237,702 clean food rows to **one row per food group and month**.
- Dropped **Plant extracts and gums**: it has an empty month (July 2017) and under 0.1% of food weight. This leaves **17 food groups x 146 months = 2,482 rows**, with no gaps.
- Built a second table with **one row per food group, country and month** (71,535 rows) for the concentration measures.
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

### Baselines (validation 2023-2024)

| Baseline | MAE (t) | RMSE (t) | sMAPE (%) | MASE |
|---|---|---|---|---|
| Seasonal naive | 3,083 | 8,703 | 27.4 | 1.12 |
| Naive | 2,838 | 8,148 | 22.0 | 0.88 |
| 12-month average | 2,512 | 6,547 | 20.8 | 0.84 |

### Decision Tree and Random Forest (Ayat, notebook Section 6.2)

| | Decision Tree | Random Forest |
|---|---|---|
| Chosen settings | max_depth 3, min_samples_leaf 40 | 300 trees, max_depth 12, max_features 0.5, min_samples_leaf 5 |
| Features | core (27) | core (27) |
| Validation MAE (t) / RMSE (t) | 2,336 / 6,170 | 2,263 / 6,330 |
| Validation sMAPE (%) / MASE | 19.2 / 0.78 | 18.6 / 0.74 |
| MAE vs 12-month average | -7.0% | -9.9% |
| MAE vs seasonal naive | -24.2% | -26.6% |
| Groups better than their best baseline | 9 of 17 | 12 of 17 |
| Rolling origin 2019-2024, mean MASE | 0.80 | 0.76 |
| Years better than the 12-month average | 4 of 6 | 5 of 6 |

- The **Random Forest** is the best model so far. It beats all three baselines and has the lowest error in 5 of 6 years from 2019 to 2024. It loses only in 2020 (COVID-19).
- The gain over the strongest baseline (12-month average) is modest, about 10%. The forest is worse for Vegetables (-33%) and Cocoa (-20%).
- The **Decision Tree** learned simple rules: a month far below the recent level is followed by more low months, March-May is about 12% above the level, and very unsettled groups tend to fall back.
- Last month's value is the most important feature. The extra features (Ramadan, Eid, price, concentration) did not improve either model.

### Baselines and Linear Regression (Maryam, notebook Section 6.1)

_To be added._

### Gradient Boosting and XGBoost (Haleema, notebook Section 6.3)

_To be added._

### Final test on 2025 (notebook Section 7)

_To be added after all models are tuned._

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
report/
  Qatar_Food_Import_Monitoring_Report.docx   IEEE report (draft)
  make_report_figures.py                     builds the column-width figures for the report
  figures/                                   report figures
qataImports-draft.ipynb          main notebook
requirements.txt
```
