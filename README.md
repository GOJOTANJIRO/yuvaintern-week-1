# Telco Customer Churn — Data Preprocessing (Week 1)

Week 1 task for the **AI Pioneers Internship (Machine Learning)**: load a sample dataset, clean it, explore it with Pandas and NumPy, select features, encode categorical variables, scale numeric features, and document every step.

The sample dataset is the IBM **Telco Customer Churn** dataset: 7,043 customers of a fictional telecom company with 21 columns (demographics, subscribed services, contract and billing details, and the target `Churn`).

Repository: <https://github.com/GOJOTANJIRO/yuvaintern-week-1>

## Deliverables

| What | Where |
|---|---|
| Week 1 report (upload this to the task form) | `docs/Week1_Task_Report.docx` |
| Report source (Markdown) | `docs/Week1_Task_Report.md` |
| Description for the submission form (357 words) | `docs/Submission_Description.txt` |
| Cleaned dataset | `outputs/cleaned_telco_churn.csv` |
| Encoded + scaled train/test sets | `outputs/train_processed.csv`, `outputs/test_processed.csv` |
| EDA charts | `outputs/plots/` |
| Key numbers from the run | `outputs/summary.json` |

## Dataset

- Source: [IBM Telco Customer Churn (GitHub)](https://github.com/IBM/telco-customer-churn-on-icp4d)
- Raw file: `data/raw/Telco-Customer-Churn.csv` (7,043 rows × 21 columns, 970 KB)
- Class balance: 5,174 not churned (73.46%) / 1,869 churned (26.54%)

## What the pipeline does

1. **Load & inspect** — `pandas.read_csv`, column types, shape, missing values, duplicates.
2. **Clean** — strip stray whitespace, drop duplicate rows (none found), convert `TotalCharges` from text to numeric.
3. **Missing values** — 11 rows have a blank `TotalCharges`; all of them have `tenure = 0` (new customers with no billing history), so they are filled with `0` instead of a mean/median. The code raises an error if a missing value ever appears for a customer with non-zero tenure.
4. **EDA** — target balance, descriptive statistics, distributions, correlation heatmap and top features correlated with churn (charts 01–07 in `outputs/plots/`).
5. **Outliers** — IQR fences on `tenure`, `MonthlyCharges` and `TotalCharges` flag 0 rows. Box plots by churn show 109 high-value churners in the 52–72 month tenure range; these are real long-term customers, so they are kept.
6. **Feature selection** — drop `customerID` (unique identifier). Keep the 19 informative features; `TotalCharges` is kept despite 0.83 correlation with `tenure` because it is not a duplicate.
7. **Split** — stratified 80/20 train/test split (5,634 / 1,409 rows, same 26.54% churn rate in both) **before** encoding and scaling.
8. **Encoding** — 6 binary columns mapped to 0/1; 10 multi-category columns one-hot encoded with `drop_first=True` (train categories only, test columns aligned). Seven one-hot columns are exact copies/inverses of earlier columns and are dropped, leaving **23 features** (3 numeric + 20 binary/one-hot).
9. **Scaling** — `StandardScaler` fit on the training split only and applied to test; numeric features end up with mean 0 and standard deviation 1 on train.

Final processed shape: `train_processed.csv` 5,634 × 24, `test_processed.csv` 1,409 × 24 (23 features + `Churn`).

## Project layout

```
telco-churn-preprocessing/
├── data/raw/Telco-Customer-Churn.csv
├── main.py                      # runs the whole pipeline
├── src/
│   ├── data_loader.py           # loads and validates the raw CSV
│   ├── preprocessing.py         # cleaning, split, encoding, scaling, redundancy removal
│   └── visualizations.py        # 7 report charts
├── tests/test_preprocessing.py  # 10 unittest checks
├── outputs/                     # cleaned/processed CSVs, summary.json, plots/
├── docs/                        # Week 1 report (.docx + .md), submission description
├── requirements.txt
└── README.md
```

## Run it

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python main.py
python -m unittest discover -s tests -v
```

The pipeline needs no arguments. It rewrites everything in `outputs/` in a few seconds.

To rebuild the Word report from the Markdown source (requires [Pandoc](https://pandoc.org/)):

```bash
cd docs
pandoc Week1_Task_Report.md -o Week1_Task_Report.docx
```

## Notes

- `data/raw/Telco-Customer-Churn.csv` is committed, so a fresh clone runs offline.
- No machine-learning model is trained here; this is the preprocessing stage that later modelling will build on.
- All numbers in the report come from one run of `python main.py` (see `outputs/summary.json`): 7,043 clean rows, 11 imputed `TotalCharges` values, 16 categorical features (6 binary + 10 multi-category, counting `SeniorCitizen` as binary), 23 final features.
