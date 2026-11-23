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
| Mean of last 6 months | 22.7% |
| Last month | 22.1% |
| Mean of last 12 months | 22.0% |
| Linear Regression (Ridge α=100, 5-year window) | 18.8% |
| Decision Tree (depth 8, 3-year window) | 22.6% |
| Gradient Boosting (scikit-learn, 3-year window) | 19.1% |
| **Random Forest (5-year window), the chosen model** | **17.7%** |
| XGBoost (tuned: learning rate 0.03, depth 5, lambda 1; all data; needs `xgboost`) | 18.0% |

- **RQ2:** Yes. Random Forest has about a 35% smaller error than the seasonal baseline and beats it in all 12 test months; it beats the 6-month mean in 11 of 12. It is about 4 to 5 points better than the simple rules (last month, 6- and 12-month means).
- **Why the gain over the simple rules is modest:** a forecast that already knows the following month is no better than the model; three jumpy groups (Cereals, Live meat animals, Sugar) carry 42% of the error, and part of it looks like product mix (Notebook 04, 7.3c and 7.3d).
- **RQ1, watch first:** Live meat animals, Sugar and confectionery, Cereals, Fats and oils, Prepared meat and fish. Meat is the most concentrated group (57% from Brazil) but steady.
- **16 features, all known at forecast time:** lags, averages, month, Ramadan, World Cup, blockade last month, and 6 **shipment-pattern features** that say whether last month was one large record or steady supply (Notebook 03, 5.3c). They lower the validation error of LR by 0.5 and of RF by 0.3 points; past price per tonne was tested and adds nothing (Notebook 04, 6.7).

## Team contributions
| Member | Contribution |
|---|---|
| **Ayat Al Khulaqi** | **Decision Tree and Random Forest** (Notebook 04, 6.3a and 6.3b) |
| **Maryam Alkhaldi** | **Seasonal baseline, simple rules and Linear Regression** (Notebook 04, 6.1 and 6.2) |
| **Haleema Sadia** | **Gradient Boosting and XGBoost** (Notebook 04, 6.4a and 6.4b) |
| Shared | **Loading, cleaning, food-group choice and EDA:** Ayat built the first version; Maryam extended and refined it and combined both versions into the final notebooks. Also framing, features, the training-window experiment, evaluation, watch list, deployment and monitoring |

## How the project is organised (course lifecycle, Lectures 02 and 11)
| Notebook | Stages | Main output |
|---|---|---|
| `01_frame_acquire_prepare.ipynb` | 1 Frame · 2 Acquire & understand · 3 Prepare | `data/processed/clean_rows_ch01_24.csv.gz` |
| `02_explore.ipynb` | 4 Explore (food-group choice, regimes, variability, seasonality, concentration, EDA conclusion) | `monthly_groups.csv`, `food_groups.csv`, `outputs/eda_summary.csv` |
| `03_features.ipynb` | 5 Engineer features | `data/processed/features.csv` |
| `04_model_validate.ipynb` | 6 Model (baselines and LR: Maryam; DT and RF: Ayat; Gradient Boosting and XGBoost: Haleema) · 7 Evaluate on validation | `outputs/experiment_log.csv`, `validation_results.csv`, `frozen_choice.json` |
| `05_test_deploy_monitor.ipynb` | 7 Final test (2025) · 8 Deploy & communicate · 9 Monitor & maintain · Limitations · Conclusion · References | `outputs/test_results_2025.csv`, `watch_list.csv`, `forecast_2026_03.csv` |

`src/helpers.py` holds the few functions used by more than one notebook: metrics, the walk-forward loop and the chart style. Charts are saved in `figures/`.

## Data
Qatar Open Data portal (Planning and Statistics Authority), monthly import records by HS code and country of origin:
- 2014 to 2018: https://www.data.gov.qa/explore/dataset/qatar-imports-2014-2018/
- 2019 to 2024: https://www.data.gov.qa/explore/dataset/qatar-imports-2019-2024-copy/ (saved as `qatar-imports-2019-2024.csv`)
- 2025 to 2026: https://www.data.gov.qa/explore/dataset/qatar-imports-2025-2026/

Put the three CSV files in `data/raw/`. The data is published as open data under the portal's terms of use.

## Method in short
- **Unit:** one food group (HS chapter) per month; 17 groups chosen in the EDA.
- **Target:** log of next month's weight. **Horizon:** 1 month.
- **Features:** last month, mean of the last 6 and 12 months, same month last year, month of year, Ramadan (this month and next), World Cup year, blockade in force last month, and six shipment-pattern features (last month and the last 3 months vs the 12-month mean, jumpiness of the last 6 months, months since the last spike, the largest record's share last month, and the number of records vs normal). All are known at forecast time.
- **Validation:** sliding (walk-forward). Train on the W months before month *t*, predict *t*, slide. Same 60 months (2020 to 2024) for every window and model.
- **Training window:** chosen by lowest validation MAPE among the planned windows (6 months, 1, 3, 5 years and all data): 5 years (RF, LR), 3 years (DT, GB), all data (XGBoost). A finer check with 2, 4, 6 and 7 years shows the same shape; 4 years is lower by only 0.1 points for RF, so the planned choice was kept.
- **Test:** 2025, walk-forward with the frozen choice, used once. **Monitoring:** Jan to Feb 2026.
- **Cleaning:** suspected unit errors are found by comparing each row with the typical price from **earlier months only**.
- **Value check:** value (QR) is also forecast as a second view (Notebook 04, 7.3d; Notebook 05); the main target stays weight.

## How to run
```bash
pip install -r requirements.txt
cd notebooks
# run 01 -> 02 -> 03 -> 04 -> 05 in order
# run time: 01 about 1 min, 02 about 1 min, 03 about 30 s, 04 about 30 min (9 windows, plus XGBoost), 05 about 1 to 3 min
```
Random seeds are fixed (`SEED = 42` in `src/helpers.py`).

## Status
- XGBoost (Notebook 04, 6.4b; Notebook 05 test) runs only where `pip install xgboost` works; without it, the notebooks skip it and use scikit-learn's gradient boosting for the boosting step. XGBoost is tuned in 6.6 (18 settings) and runs on one thread, so its results are the same on every computer.

## Use of generative AI
As required by the course brief, we acknowledge that we used **Claude (Anthropic)**, a generative AI assistant, during this project. We used it to:
- review our code and notebooks for errors, leakage risks and unclear wording
- suggest and draft code for checks, charts and experiments (for example the in-between training windows, the value check, the "why is the gap small" analysis and the shipment-pattern features)
- help restructure and edit the markdown explanations, the report draft and the slides

Every analysis was run by us, and all results, decisions and interpretations were checked by the group against the outputs. The group is responsible for the content.
