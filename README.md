# Qatar Food Import Monitoring

DSAI 5101 Principles of Data Science and Machine Learning, Fall 2026.
Team: Ayat Al Khulaqi, Maryam Alkhaldi, Haleema Sadia.

We analyse Qatar's monthly food imports (January 2014 to February 2026) to answer two questions:

- **RQ1:** Which food groups need closer monitoring because they depend on few source countries, change a lot from month to month, or are hard to forecast?
- **RQ2:** Can machine learning forecast next month's imported weight better than a simple seasonal baseline?

## Data

There are three files from the State of Qatar Open Data portal (https://www.data.gov.qa):

| File | Period | Rows |
|---|---|---|
| `dataset/raw/qatar_imports_2014_2018.csv` | 2014-2018 | 644,486 |
| `dataset/raw/qatar_imports_2019_2024.csv` | 2019-2024 | 830,494 |
| `dataset/raw/qatar_imports_2025_2026.csv` | Jan 2025 - Feb 2026 | 252,048 |

TODO: add the exact link to each dataset and the access date.

The raw files are kept untouched. All cleaning is done in the notebook.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook qataImports-draft.ipynb
```

Run all cells from top to bottom. The random seed is fixed (`SEED = 42`).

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
  prepared/                      written by Sections 3-4 of the notebook
    group_month.csv              one row per food group and month (17 groups x 146 months)
    group_country_month.csv      one row per food group, country and month
    watch_list_eda.csv           first monitoring ranking (Section 4.10)
    features.csv                 shared feature table: target, features, split (Section 5)
    val_predictions_dt_rf.csv    validation predictions of the Decision Tree and Random Forest (Section 6.2)
figures/                         figures for the report and slides (EDA: 1-7, features: 8, models: 9-12)
qataImports-draft.ipynb          main notebook
requirements.txt
```
