# Week 1 Task Report: Python for Machine Learning & Data Preprocessing

**AI Pioneers Internship — Machine Learning Internship**

**Name:** [Your Name]  
**Task:** Week 1 — Python for Machine Learning & Data Preprocessing  
**Dataset:** IBM Telco Customer Churn  
**Date:** 27 December 2026

---

## 1. Objective

The Week 1 task asked me to understand the basics of Machine Learning with Python and to practice the full data-preprocessing workflow: loading data, cleaning it, handling missing values, selecting features, encoding categorical variables, normalising numeric variables and doing exploratory data analysis with Pandas and NumPy.

As a deliverable I chose the **Telco Customer Churn** sample dataset, took it from a raw CSV to a model-ready table, and wrote this report to document every step and every decision. The code is in the accompanying GitHub repository and can be re-run with `python main.py`.

## 2. Dataset

| Item | Detail |
|---|---|
| Source | IBM Telco Customer Churn (public GitHub repository) |
| Raw file | `data/raw/Telco-Customer-Churn.csv` |
| Size | 7,043 rows × 21 columns (about 970 KB) |
| Target | `Churn` — whether the customer left the company (Yes / No) |
| Features | 19 customer features: demographics, subscribed services, contract, billing and charges |
| Identifier | `customerID` (one unique value per row) |

The columns are a mix of three numeric fields (`tenure`, `MonthlyCharges`, `TotalCharges`), one integer-coded binary field (`SeniorCitizen`, values 0/1) and text fields describing gender, partner, dependents, phone and internet services, contract type, payment method and the target.

## 3. Tools and reproducibility

Python 3.11 was used with Pandas 3.1.2, NumPy 2.4.6, scikit-learn 1.9.1, Matplotlib 3.11.2 and Seaborn 0.13.2.

```bash
python -m venv .venv
pip install -r requirements.txt
python main.py                          # rebuilds all outputs
python -m unittest discover -s tests -v # 10 checks
```

| Repository path | Purpose |
|---|---|
| `main.py` | Runs the complete pipeline end to end |
| `src/data_loader.py` | Loads the CSV and validates the expected columns |
| `src/preprocessing.py` | Cleaning, missing values, outliers, feature selection, split, encoding, scaling |
| `src/visualizations.py` | Produces the seven charts used in this report |
| `tests/test_preprocessing.py` | Unit tests for each non-trivial preprocessing rule |
| `outputs/` | Cleaned CSV, processed train/test CSV, `summary.json`, `plots/` |

All numbers in this report come from a single run of `python main.py`; the same numbers are stored in `outputs/summary.json`.

## 4. Step 1 — Loading the data and first inspection

The data was loaded with `pandas.read_csv`. The first inspection checked shape, column types, missing values and duplicate rows.

- Shape: **7,043 rows × 21 columns**.
- Types: 18 text (`object`) columns, 2 integer columns (`SeniorCitizen`, `tenure`) and 1 float column (`MonthlyCharges`).
- `TotalCharges` was read as **text**, which is unusual for an amount column.
- `df.isna().sum()` reported **zero missing values in every column**, but that was misleading. After checking for blank strings, 11 rows in `TotalCharges` contained only whitespace. Pandas does not treat a blank text field as missing when the column is text.
- There were **0 duplicate rows** and **0 duplicate `customerID` values**.

```python
raw = pd.read_csv("data/raw/Telco-Customer-Churn.csv")
raw.shape                    # (7043, 21)
raw["TotalCharges"].dtype    # object
```

**Figure 1 — Missing / blank values per column in the raw data**

![Missing values per column](../outputs/plots/01_missing_values.png)

## 5. Step 2 — Cleaning and handling missing values

The following fixes were applied in `clean_data()`:

1. **Whitespace:** every text column was stripped of leading and trailing spaces.
2. **Duplicate rows:** checked and removed with `drop_duplicates()`. None were found, so all 7,043 rows were kept.
3. **Type conversion:** `TotalCharges` was converted with `pd.to_numeric(..., errors="coerce")`. The 11 blank values became `NaN` instead of silently breaking arithmetic.
4. **Missing-value treatment:** all 11 rows with a missing `TotalCharges` have `tenure = 0`. These are brand-new customers who have not been billed yet, so their total charges are logically **0**, not the column mean or median. The blanks were filled with `0`.
5. **Safety guard:** the code raises a `ValueError` if `TotalCharges` is ever missing for a customer with non-zero tenure. In that case 0 would be wrong and the row should be reviewed instead of guessed.

**Result of cleaning:** 7,043 rows, 21 columns, **0 missing values**, `TotalCharges` is now `float64`. The cleaned table is saved as `outputs/cleaned_telco_churn.csv`.

| Check | Before | After |
|---|---|---|
| Rows | 7,043 | 7,043 |
| Columns | 21 | 21 |
| Duplicate rows | 0 | 0 |
| Blank / missing cells | 11 (all in `TotalCharges`) | 0 |
| `TotalCharges` dtype | text (`object`) | `float64` |
| Rows dropped | — | 0 |

## 6. Step 3 — Exploratory data analysis with Pandas and NumPy

### 6.1 Target balance

| Churn | Customers | Share |
|---|---|---|
| No | 5,174 | 73.46% |
| Yes | 1,869 | 26.54% |

The target is moderately imbalanced. Accuracy alone would be a misleading metric for a later model (predicting "No" for everyone would already score 73.46%), so precision, recall and F1 should be reported in later weeks. The imbalance is also the reason for a **stratified** train/test split in Step 6.

**Figure 2 — Churn distribution**

![Target balance](../outputs/plots/02_target_balance.png)

### 6.2 Numeric feature summary

| Feature | Mean | Std | Min | 25% | Median | 75% | Max |
|---|---|---|---|---|---|---|---|
| `tenure` (months) | 32.37 | 24.56 | 0 | 9.00 | 29.00 | 55.00 | 72 |
| `MonthlyCharges` ($) | 64.76 | 30.09 | 18.25 | 35.50 | 70.35 | 89.85 | 118.75 |
| `TotalCharges` ($) | 2279.73 | 2266.79 | 0.00 | 398.55 | 1394.55 | 3786.60 | 8684.80 |

`tenure` is spread almost across the whole 0–72 month range, with many new customers (0–1 month) and another cluster around 72 months. `MonthlyCharges` has a wide, slightly left-skewed spread with peaks around the low-20s and 70–100 dollars. `TotalCharges` is strongly right-skewed: the median (1,394.55) is far below the mean (2,279.73), because total charges accumulate with tenure.

**Figure 3 — Distributions of the three numeric features**

![Numeric distributions](../outputs/plots/03_numeric_distributions.png)

### 6.3 Relationship with churn

Comparing group means makes the churn pattern easy to see:

| Churn | Mean tenure | Mean MonthlyCharges | Mean TotalCharges |
|---|---|---|---|
| No | 37.6 | 61.3 | 2,549.9 |
| Yes | 18.0 | 74.4 | 1,531.8 |

Customers who left had been with the company roughly **half as long** and paid **about $13 more per month**. Contract type shows the same story: churn rates are **42.7%** for month-to-month contracts, **11.3%** for one-year contracts and only **2.8%** for two-year contracts.

**Figure 4 — Correlation between numeric features and churn**

![Correlation heatmap](../outputs/plots/05_correlation_heatmap.png)

`TotalCharges` is strongly correlated with `tenure` (0.83) and with `MonthlyCharges` (0.65), which is expected because total charges are roughly tenure multiplied by monthly charges. `tenure` has the strongest linear relationship with churn (−0.35).

**Figure 5 — Top 15 encoded features correlated with churn (training split)**

![Top churn correlations](../outputs/plots/06_churn_correlations.png)

The largest correlations with churn are `tenure` (−0.35), fibre-optic internet (+0.31), electronic-check payment (+0.31) and two-year contract (−0.30). These are linear correlations only; they are useful for a first look but do not prove causation or capture non-linear effects.

## 7. Step 4 — Outlier analysis

Outliers were checked on the three numeric columns with the IQR rule (values below Q1 − 1.5 × IQR or above Q3 + 1.5 × IQR):

| Feature | Q1 | Q3 | IQR | Lower fence | Upper fence | Outliers |
|---|---|---|---|---|---|---|
| `tenure` | 9.00 | 55.00 | 46.00 | −60.00 | 124.00 | 0 (0.00%) |
| `MonthlyCharges` | 35.50 | 89.85 | 54.35 | −46.02 | 171.38 | 0 (0.00%) |
| `TotalCharges` | 398.55 | 3786.60 | 3388.05 | −4683.52 | 8868.67 | 0 (0.00%) |

No overall outliers were flagged, and **no rows were removed or capped**. Monthly charges are bounded at 118.75 and tenure at 72 months, so the fences are wide and the extreme values are still plausible customers.

One detail is worth noting from the box plots below: when the data is split by churn, 109 churners with `TotalCharges` above $5,626.50 appear as points outside the churn-group whisker. All of them have tenure between 52 and 72 months (median 65), so they are long-standing customers who paid a lot over time. They are real observations, not data-entry errors. Removing them would delete exactly the high-value customers the business cares about, so I kept them; scaling in Step 8 limits their influence on distance-based methods.

**Figure 6 — Numeric features by churn (overall IQR outlier count is 0 for all three)**

![Outlier box plots](../outputs/plots/04_outliers_boxplots.png)

## 8. Step 5 — Feature selection

The raw table has 21 columns. The selection decisions were:

- **Drop `customerID`:** it is unique for every row (7,043 distinct values) and carries no generalisable information; keeping it would let a model memorise the training customers.
- **Keep the target `Churn`** separate from the features.
- **Keep all 19 remaining features:** none is constant (no zero-variance column), none is all-missing, and none is a duplicate of another column.
- **`TotalCharges` and `tenure` are correlated (0.83) but not duplicates.** `TotalCharges` depends on both tenure and monthly charges, so it carries additional information and was kept. Multicollinearity is worth keeping in mind when interpreting linear-model coefficients.

After removing the identifier, 19 features are available for encoding (`19 features + 1 target = 20 columns`).

## 9. Step 6 — Train/test split

The cleaned data was split **before** encoding and scaling, so every statistic learned during preprocessing comes from the training data only:

```python
train_df, test_df = train_test_split(
    clean_df, test_size=0.2, random_state=42, stratify=clean_df["Churn"]
)
```

| Split | Rows | Churned | Churn rate |
|---|---|---|---|
| Train (80%) | 5,634 | 1,495 | 26.54% |
| Test (20%) | 1,409 | 374 | 26.54% |
| Total | 7,043 | 1,869 | 26.54% |

Stratification kept the churn rate identical in both splits, and `random_state=42` makes the split reproducible. The test split is held out and should not be used for decisions until final model evaluation.

## 10. Step 7 — Encoding categorical variables

Machine-learning algorithms need numeric input, so the 16 categorical features were encoded in two groups.

**Binary columns → 0/1.** Six columns have two meaningful values and were mapped directly:

| Column | Mapping |
|---|---|
| `gender` | Male = 1, Female = 0 |
| `SeniorCitizen` | Yes (1) = 1, No (0) = 0 |
| `Partner`, `Dependents`, `PhoneService`, `PaperlessBilling` | Yes = 1, No = 0 |

`SeniorCitizen` was already stored as 0/1, but it is conceptually categorical (senior or not), so it was mapped explicitly as a binary feature.

**Multi-category columns → one-hot encoding.** Ten columns have no natural order and were encoded with `pd.get_dummies(..., drop_first=True)`:

- `MultipleLines` (3 values)
- `InternetService` (3 values)
- `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` (3 values each)
- `Contract` (3 values)
- `PaymentMethod` (4 values)

`drop_first=True` drops one baseline category per column to avoid the dummy-variable trap (perfect multicollinearity). The categories were learned from the training split only; the test set was reindexed to the training columns, and any category unseen in training would be filled with 0.

**Removing redundant one-hot columns.** After encoding, seven generated columns were exact copies or exact inverses of an earlier column:

- `MultipleLines_No phone service` is the inverse of `PhoneService`.
- `OnlineSecurity_No internet service`, `OnlineBackup_No internet service`, `DeviceProtection_No internet service`, `TechSupport_No internet service`, `StreamingTV_No internet service` and `StreamingMovies_No internet service` are all identical to `InternetService_No` (they are all 1 only when the customer has no internet service).

Keeping them would add seven duplicate dimensions with no new information. They were dropped from both splits.

| Stage | Columns |
|---|---|
| Raw table | 21 |
| Drop `customerID` and separate target | 19 features |
| After binary mapping + one-hot encoding | 30 features (3 numeric + 27 binary/one-hot) |
| After removing 7 redundant columns | **23 features** (3 numeric + 20 binary/one-hot) |

The 23 features are `tenure`, `MonthlyCharges`, `TotalCharges`, plus `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `PhoneService`, `PaperlessBilling`, `MultipleLines_Yes`, `InternetService_Fiber optic`, `InternetService_No`, `OnlineSecurity_Yes`, `OnlineBackup_Yes`, `DeviceProtection_Yes`, `TechSupport_Yes`, `StreamingTV_Yes`, `StreamingMovies_Yes`, `Contract_One year`, `Contract_Two year`, `PaymentMethod_Credit card (automatic)`, `PaymentMethod_Electronic check` and `PaymentMethod_Mailed check`. All are numeric and contain no missing values.

## 11. Step 8 — Normalisation (scaling) of numeric features

The three numeric features have very different ranges: tenure goes up to 72, monthly charges to about 119 and total charges to about 8,685. Distance-based and gradient-based algorithms would let `TotalCharges` dominate the others. I applied **z-score standardisation** with `StandardScaler`:

$$z = \frac{x - \mu}{\sigma}$$

The scaler was fitted on the **training split only** and then applied to the test split using the same training mean and standard deviation. Fitting on the full dataset would leak test-set information into preprocessing.

| Feature | Train mean (scaler) | Train std (scaler) |
|---|---|---|
| `tenure` | 32.4851 | 24.5666 |
| `MonthlyCharges` | 64.9300 | 30.1354 |
| `TotalCharges` | 2299.3347 | 2279.0020 |

After scaling, all three features have mean 0 and standard deviation 1 on the training split. The binary and one-hot columns were left as 0/1 because they are already on the same two-point scale. Min-max scaling to [0, 1] was considered, but z-score keeps the skewed `TotalCharges` distribution without squeezing most customers into a narrow band, and it is the common choice for linear and distance-based models. Tree-based models do not need scaling, so scaling is harmless for them.

**Figure 7 — Numeric features before and after standardisation**

![Scaling before and after](../outputs/plots/07_scaling_before_after.png)

## 12. Result and outputs

| File | Content |
|---|---|
| `outputs/cleaned_telco_churn.csv` | 7,043 × 21, cleaned but human-readable (original categories and `Churn` labels kept) |
| `outputs/train_processed.csv` | 5,634 × 24 — 23 encoded/scaled features + `Churn` (1 = yes) |
| `outputs/test_processed.csv` | 1,409 × 24 — same 23 features + `Churn`, scaled with training statistics |
| `outputs/summary.json` | Every statistic used in this report |
| `outputs/plots/*.png` | Seven figures (01–07) |

The final feature matrix is fully numeric, with no missing values, consistent columns in train and test, and a separate held-out test set ready for a baseline model in the next task.

## 13. Checks

Ten `unittest` checks cover the logic that could silently break the result:

1. `TotalCharges` becomes numeric and the 11 blanks become 0.
2. Cleaning refuses to impute 0 when a missing `TotalCharges` has non-zero tenure.
3. Duplicate rows are removed.
4. `customerID` is dropped before modelling.
5. The split is disjoint, 80/20 and stratified (both sides 26.54% churn).
6. Encoding returns numeric features only and a binary 0/1 target.
7. Exact-copy and inverse one-hot columns are removed.
8. Unseen test categories are filled with 0 and column order is preserved.
9. Scaler is fitted on train only: train numeric mean 0 / std 1, test transformed with train statistics.
10. IQR helper flags an obvious synthetic outlier.

All ten tests pass (`Ran 10 tests ... OK`).

## 14. What I learned

- **Missing data can hide behind the wrong dtype.** `TotalCharges` had no `NaN` values, but it was a text column with 11 blank strings. Checking `isna()` alone would have missed them; converting to numeric with `errors="coerce"` made the problem visible.
- **Imputation should follow the meaning of the column.** The 11 blanks all had `tenure = 0`, so 0 was the correct value. A mean or median would have invented charges for customers who had never been billed. The guard in the code makes the assumption explicit instead of silent.
- **Preprocessing must be fitted on the training split.** Encoding categories and scaling statistics were learned from train only and then applied to test, which prevents data leakage.
- **Encoding can create redundant columns.** One-hot encoding of service columns produced six copies of "no internet service" and one inverse of "no phone service". Removing them reduced the feature count from 30 to 23 with no loss of information.
- **Outliers need context.** Churners with high total charges looked like outliers inside their group, but their tenure showed they were simply long-term customers. I kept them rather than deleting real data.
- **Pandas and NumPy complement each other.** Pandas was convenient for grouped means, crosstabs, quantiles and reshaping for plots, while NumPy handled the array-level operations underneath and is the right tool once data is numeric.

Overall this task gave me a repeatable preprocessing checklist: inspect, clean, handle missing values, explore, check outliers, select features, split, encode, scale, and verify each step with a test.

---

*GitHub repository: https://github.com/GOJOTANJIRO/telco-churn-preprocessing*

*Prepared for the AI Pioneers Internship — Machine Learning Internship, Week 1.*
