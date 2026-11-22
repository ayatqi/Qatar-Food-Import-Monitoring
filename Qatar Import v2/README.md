# Qatar Food Import Monitoring

**DSAI 5101: Principles of Data Science & Machine Learning · UDST · Fall 2026 · Group 3**
Ayat Al Khulaqi (60324670) · Maryam Alkhaldi (60322320) · Haleema Sadia (60328150)

## Research questions
- **RQ1:** Which food groups need closer monitoring because they depend on few source countries, change a lot from month to month, or are hard to forecast?
- **RQ2:** Can machine learning forecast **next month's** imported weight (tonnes) per food group better than a simple seasonal baseline (same month last year)?

## Main results
| | 2025 test MAPE |
|---|---|
| Seasonal baseline (same month last year) | 27.3% |
| Best simple rule (mean of last 6 months) | 22.7% |
| Linear Regression (Ridge α=100, 5-year window) | 19.5% |
| **Random Forest (depth 6, 3-year window), the chosen model** | **19.6%** |
| XGBoost (depth 4, learning rate 0.03, 3-year window) | 20.2% |
| Gradient Boosting (depth 2, learning rate 0.1, 3-year window) | 20.6% |

- **RQ2:** Yes. ML has about a 28% smaller error than the seasonal baseline, and is about 3 points better than the best simple rule. All four ML models beat both. Random Forest was chosen on validation (MAPE 21.7%, tied with XGBoost at 21.7%) and kept for the test.
- **RQ1, watch first:** Live meat animals, Sugar and confectionery, Cereals, Fats and oils, Prepared meat and fish (Meat is next: 57% from Brazil).

## How the project is organised (course lifecycle, Lecture 02)
| Notebook | Stages | Main output |
|---|---|---|
| `01_frame_acquire_prepare.ipynb` | 1 Frame · 2 Acquire, clean & understand · 3 Prepare | `data/processed/clean_rows_ch01_24.csv.gz` |
| `02_explore.ipynb` | 4 Explore (food-group choice, regimes, variability, seasonality, concentration, EDA conclusion) | `monthly_groups.csv`, `food_groups.csv`, `outputs/eda_summary.csv` |
| `03_features.ipynb` | 5 Engineer features | `data/processed/features.csv` |
| `04_model_validate.ipynb` | 6 Model (baselines and LR: Maryam; RF: Ayat; Gradient Boosting and XGBoost: Haleema) · 7 Evaluate on validation | `outputs/experiment_log.csv`, `validation_results.csv`, `frozen_choice.json` |
| `05_test_deploy_monitor.ipynb` | 7 Final test (2025) · 8 Deploy & communicate · 9 Monitor & maintain | `outputs/test_results_2025.csv`, `watch_list.csv`, `forecast_2026_03.csv` |

`src/helpers.py` holds the few functions used by more than one notebook: metrics, the walk-forward loop and the chart style. Charts are saved in `figures/`.

## Data
Qatar Open Data portal (Planning and Statistics Authority), monthly import records by HS code and country of origin:
- 2014 to 2018: https://www.data.gov.qa/explore/dataset/qatar-imports-2014-2018/
- 2019 to 2024: https://www.data.gov.qa/explore/dataset/qatar-imports-2019-2024-copy/ (saved as `qatar-imports-2019-2024.csv`)
- 2025 to 2026: https://www.data.gov.qa/explore/dataset/qatar-imports-2025-2026/

Put the three CSV files in `data/raw/`.

## Method in short
- **Unit:** one food group (HS chapter) per month; 17 groups chosen in the EDA.
- **Target:** log of next month's weight. **Horizon:** 1 month.
- **Features:** last month, mean of the last 6 and 12 months, same month last year, month of year, and blockade/COVID/FIFA flags. All are built from past months only.
- **Validation:** sliding (walk-forward). Train on the W months before month *t*, predict *t*, slide. Same 60 months (2020 to 2024) for every window and model.
- **Training window:** chosen by experiment (6 months, 1, 3, 5 years, all data). Best: 3 years (RF, Gradient Boosting, XGBoost) and 5 years (LR).
- **Test:** 2025, walk-forward with the frozen choice, run once. **Monitoring:** Jan to Feb 2026.

## How to run
```bash
pip install -r requirements.txt
cd notebooks
# run 01 -> 02 -> 03 -> 04 -> 05 in order (04 takes about 25 minutes, mostly the window
# experiment and tuning of the four models; the others take under a minute each)
```
Random seeds are fixed (`SEED = 42` in `src/helpers.py`).

## Status
- All four models are in Notebook 04: Linear Regression (Maryam), Random Forest (Ayat), Gradient Boosting and XGBoost (Haleema, section 6.4). All are scored on the 2025 test in Notebook 05.
