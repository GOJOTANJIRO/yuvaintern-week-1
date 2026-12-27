# Week 1 Task Report: Python for Machine Learning & Data Preprocessing

**AI Pioneers Internship, Machine Learning Internship**

**Name:** [Your Name]  
**Task:** Week 1: Python for Machine Learning & Data Preprocessing  
**Dataset:** IBM Telco Customer Churn  
**Date:** 27 December 2026

---

## 1. Objective

For the Week 1 task I had to learn the basics of machine learning with Python and work through a complete data-preprocessing pipeline: loading a dataset, cleaning it, handling missing values, selecting features, encoding categorical variables, scaling numeric variables, and doing exploratory data analysis with Pandas and NumPy.

I used the Telco Customer Churn sample dataset as the deliverable. It starts as a raw CSV and ends up as a model-ready table. This report explains each step and why I made the choices I did. The code is in the linked GitHub repository and runs end to end with `python main.py`.

## 2. Dataset

| Item | Detail |
|---|---|
| Source | IBM Telco Customer Churn (public GitHub repository) |
| Raw file | `data/raw/Telco-Customer-Churn.csv` |
| Size | 7,043 rows × 21 columns (about 970 KB) |
| Target | `Churn`: whether the customer left the company (Yes / No) |
| Features | 19 customer features: demographics, subscribed services, contract, billing and charges |
| Identifier | `customerID` (one unique value per row) |

The table has three numeric columns (`tenure`, `MonthlyCharges`, `TotalCharges`), one integer-coded binary field (`SeniorCitizen`, stored as 0/1), and text columns covering gender, partner, dependents, phone and internet services, contract type, payment method and the target.

## 3. Tools and reproducibility

Everything was run on Python 3.11 with Pandas 3.1.2, NumPy 2.4.6, scikit-learn 1.9.1, Matplotlib 3.11.2 and Seaborn 0.13.2.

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

Every number in this report comes from one run of `python main.py` and is also saved in `outputs/summary.json`.

## 4. Step 1: Loading the data and first inspection

I loaded the file with `pandas.read_csv` and checked the shape, column types, missing values and duplicate rows first.

- The table has 7,043 rows and 21 columns: 18 text (`object`) columns, 2 integer columns (`SeniorCitizen`, `tenure`) and 1 float column (`MonthlyCharges`).
- `TotalCharges` was read as text, even though it holds amounts.
- `df.isna().sum()` showed zero missing values in every column. That was misleading: 11 rows in `TotalCharges` contained only whitespace. Pandas does not count a blank string as missing when the column is text.
- There were no duplicate rows and no duplicate `customerID` values.

```python
raw = pd.read_csv("data/raw/Telco-Customer-Churn.csv")
raw.shape                    # (7043, 21)
raw["TotalCharges"].dtype    # object
```

**Figure 1. Missing and blank values per column in the raw data**

![Missing values per column](../outputs/plots/01_missing_values.png)

## 5. Step 2: Cleaning and handling missing values

`clean_data()` makes five changes:

1. Strips leading and trailing whitespace from every text column.
2. Checks for duplicate rows with `drop_duplicates()`. None were found, so all 7,043 rows stayed.
3. Converts `TotalCharges` with `pd.to_numeric(..., errors="coerce")`. The 11 blanks become `NaN` instead of breaking arithmetic later.
4. Fills those 11 missing values with 0. All of them have `tenure = 0`, so these are new customers who have not been billed yet and their total charges are 0. Using the column mean or median would have invented charges for them.
5. Guards the assumption: the code raises a `ValueError` if `TotalCharges` is ever missing for a customer with non-zero tenure. In that case 0 would be wrong, and the row should be checked by hand.

After cleaning the table still has 7,043 rows and 21 columns, now with 0 missing values, and `TotalCharges` is `float64`. The cleaned table is saved as `outputs/cleaned_telco_churn.csv`.

| Check | Before | After |
|---|---|---|
| Rows | 7,043 | 7,043 |
| Columns | 21 | 21 |
| Duplicate rows | 0 | 0 |
| Blank / missing cells | 11 (all in `TotalCharges`) | 0 |
| `TotalCharges` dtype | text (`object`) | `float64` |
| Rows dropped | — | 0 |

## 6. Step 3: Exploratory data analysis with Pandas and NumPy

### 6.1 Target balance

| Churn | Customers | Share |
|---|---|---|
| No | 5,174 | 73.46% |
| Yes | 1,869 | 26.54% |

Just under three quarters of customers stayed, so the target is moderately imbalanced. Accuracy would be a poor metric on its own for a later model, since predicting "No" for everyone would already score 73.46%. Precision, recall and F1 should be reported in later weeks. The imbalance is also why the train/test split in Step 6 is stratified.

**Figure 2. Churn distribution**

![Target balance](../outputs/plots/02_target_balance.png)

### 6.2 Numeric feature summary

| Feature | Mean | Std | Min | 25% | Median | 75% | Max |
|---|---|---|---|---|---|---|---|
| `tenure` (months) | 32.37 | 24.56 | 0 | 9.00 | 29.00 | 55.00 | 72 |
| `MonthlyCharges` ($) | 64.76 | 30.09 | 18.25 | 35.50 | 70.35 | 89.85 | 118.75 |
| `TotalCharges` ($) | 2279.73 | 2266.79 | 0.00 | 398.55 | 1394.55 | 3786.60 | 8684.80 |

`tenure` spans almost the full 0–72 month range, with many new customers at 0–1 month and a second cluster around 72 months. `MonthlyCharges` is wide and slightly left-skewed, with peaks in the low 20s and around 70–100 dollars. `TotalCharges` is strongly right-skewed: the median (1,394.55) sits well below the mean (2,279.73) because charges build up over the length of the contract.

**Figure 3. Distributions of the three numeric features**

![Numeric distributions](../outputs/plots/03_numeric_distributions.png)

### 6.3 Relationship with churn

Group means show the churn pattern quickly:

| Churn | Mean tenure | Mean MonthlyCharges | Mean TotalCharges |
|---|---|---|---|
| No | 37.6 | 61.3 | 2,549.9 |
| Yes | 18.0 | 74.4 | 1,531.8 |

Customers who churned had been with the company about half as long and paid roughly $13 more per month. Contract type tells the same story: churn rates are 42.7% for month-to-month, 11.3% for one-year and 2.8% for two-year contracts.

**Figure 4. Correlation between numeric features and churn**

![Correlation heatmap](../outputs/plots/05_correlation_heatmap.png)

`TotalCharges` correlates strongly with `tenure` (0.83) and `MonthlyCharges` (0.65). That is expected, since total charges are roughly tenure multiplied by monthly charges. `tenure` has the strongest linear relationship with churn (−0.35).

**Figure 5. Top 15 encoded features correlated with churn (training split)**

![Top churn correlations](../outputs/plots/06_churn_correlations.png)

The features most correlated with churn are `tenure` (−0.35), fibre-optic internet (+0.31), electronic-check payment (+0.31) and two-year contract (−0.30). These are linear correlations, so they are only a starting point; they do not show causation and miss non-linear patterns.

## 7. Step 4: Outlier analysis

I used the IQR rule on the three numeric columns (values below Q1 − 1.5 × IQR or above Q3 + 1.5 × IQR):

| Feature | Q1 | Q3 | IQR | Lower fence | Upper fence | Outliers |
|---|---|---|---|---|---|---|
| `tenure` | 9.00 | 55.00 | 46.00 | −60.00 | 124.00 | 0 (0.00%) |
| `MonthlyCharges` | 35.50 | 89.85 | 54.35 | −46.02 | 171.38 | 0 (0.00%) |
| `TotalCharges` | 398.55 | 3786.60 | 3388.05 | −4683.52 | 8868.67 | 0 (0.00%) |

No overall outliers were flagged, so no rows were removed or capped. Monthly charges top out at 118.75 and tenure at 72 months, which keeps the fences wide and the extreme values plausible.

One thing stands out in the box plots. Once the data is split by churn, 109 churners with `TotalCharges` above $5,626.50 fall outside the churn-group whisker. All of them have tenure between 52 and 72 months (median 65), so they are long-standing customers who paid a lot over time. They are real observations, not data-entry errors. Dropping them would remove exactly the high-value customers the business cares about, so I kept them. Scaling in Step 8 limits their influence on distance-based methods.

**Figure 6. Numeric features by churn (overall IQR outlier count is 0 for all three)**

![Outlier box plots](../outputs/plots/04_outliers_boxplots.png)

## 8. Step 5: Feature selection

The raw table has 21 columns. I made four decisions:

- I dropped `customerID`. It is unique for every row (7,043 distinct values) and carries no generalisable information; a model could use it to memorise the training customers.
- I kept the target `Churn` separate from the features.
- I kept all 19 remaining features. None is constant (no zero-variance column), none is all-missing, and none duplicates another column.
- `TotalCharges` and `tenure` are correlated (0.83), but they are not duplicates. `TotalCharges` depends on both tenure and monthly charges, so it adds information and I kept it. The correlation is still worth remembering when interpreting linear-model coefficients.

With the identifier removed, 19 features go into encoding (`19 features + 1 target = 20 columns`).

## 9. Step 6: Train/test split

I split the cleaned data before encoding and scaling, so every statistic used in preprocessing is learned from the training rows only:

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

Both splits have the same churn rate thanks to stratification, and `random_state=42` makes the split reproducible. I am holding the test split out, and it should not be used for decisions until the final model evaluation.

## 10. Step 7: Encoding categorical variables

Machine-learning algorithms need numeric input, so I encoded the 16 categorical features in two groups.

**Binary columns to 0/1.** Six columns have two meaningful values and were mapped directly:

| Column | Mapping |
|---|---|
| `gender` | Male = 1, Female = 0 |
| `SeniorCitizen` | Yes (1) = 1, No (0) = 0 |
| `Partner`, `Dependents`, `PhoneService`, `PaperlessBilling` | Yes = 1, No = 0 |

`SeniorCitizen` was already stored as 0/1, but it means senior or not, so I mapped it explicitly as a binary feature.

**Multi-category columns to one-hot.** Ten columns have no natural order and were encoded with `pd.get_dummies(..., drop_first=True)`:

- `MultipleLines` (3 values)
- `InternetService` (3 values)
- `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` (3 values each)
- `Contract` (3 values)
- `PaymentMethod` (4 values)

`drop_first=True` drops one baseline category per column to avoid the dummy-variable trap (perfect multicollinearity). The categories come from the training split only. Test columns are reindexed to the training columns, and a category unseen in training would be filled with 0.

**Removing redundant one-hot columns.** Encoding left seven generated columns that were exact copies or exact inverses of an earlier column:

- `MultipleLines_No phone service` is the inverse of `PhoneService`.
- `OnlineSecurity_No internet service`, `OnlineBackup_No internet service`, `DeviceProtection_No internet service`, `TechSupport_No internet service`, `StreamingTV_No internet service` and `StreamingMovies_No internet service` are all identical to `InternetService_No` (each is 1 only when the customer has no internet service).

Keeping them would add seven duplicate dimensions with no new information, so I dropped them from both splits.

| Stage | Columns |
|---|---|
| Raw table | 21 |
| Drop `customerID` and separate target | 19 features |
| After binary mapping + one-hot encoding | 30 features (3 numeric + 27 binary/one-hot) |
| After removing 7 redundant columns | **23 features** (3 numeric + 20 binary/one-hot) |

The 23 features are `tenure`, `MonthlyCharges`, `TotalCharges`, plus `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `PhoneService`, `PaperlessBilling`, `MultipleLines_Yes`, `InternetService_Fiber optic`, `InternetService_No`, `OnlineSecurity_Yes`, `OnlineBackup_Yes`, `DeviceProtection_Yes`, `TechSupport_Yes`, `StreamingTV_Yes`, `StreamingMovies_Yes`, `Contract_One year`, `Contract_Two year`, `PaymentMethod_Credit card (automatic)`, `PaymentMethod_Electronic check` and `PaymentMethod_Mailed check`. All are numeric and contain no missing values.

## 11. Step 8: Normalisation (scaling) of numeric features

The three numeric features live on very different scales: tenure goes up to 72, monthly charges to about 119 and total charges to about 8,685. Without scaling, distance-based and gradient-based algorithms would let `TotalCharges` dominate. I used z-score standardisation with `StandardScaler`:

$$z = \frac{x - \mu}{\sigma}$$

I fitted the scaler on the **training split only** and then applied it to the test split with the same training mean and standard deviation. Fitting on the full dataset would leak test-set information into preprocessing.

| Feature | Train mean (scaler) | Train std (scaler) |
|---|---|---|
| `tenure` | 32.4851 | 24.5666 |
| `MonthlyCharges` | 64.9300 | 30.1354 |
| `TotalCharges` | 2299.3347 | 2279.0020 |

On the training split all three features now have mean 0 and standard deviation 1. I left the binary and one-hot columns as 0/1 since they already share the same two-point scale. I considered min-max scaling to [0, 1], but z-score keeps the skewed `TotalCharges` distribution without squeezing most customers into a narrow band, and it is the usual choice for linear and distance-based models. Tree-based models do not need scaling, so applying it does them no harm.

**Figure 7. Numeric features before and after standardisation**

![Scaling before and after](../outputs/plots/07_scaling_before_after.png)

## 12. Result and outputs

| File | Content |
|---|---|
| `outputs/cleaned_telco_churn.csv` | 7,043 × 21, cleaned but human-readable (original categories and `Churn` labels kept) |
| `outputs/train_processed.csv` | 5,634 × 24: 23 encoded/scaled features + `Churn` (1 = yes) |
| `outputs/test_processed.csv` | 1,409 × 24: same 23 features + `Churn`, scaled with training statistics |
| `outputs/summary.json` | Every statistic used in this report |
| `outputs/plots/*.png` | Seven figures (01–07) |

The final feature matrix is fully numeric with no missing values, the train and test sets have matching columns, and the held-out test set is ready for a baseline model in the next task.

## 13. Checks

Ten `unittest` checks cover the parts that could silently break the result:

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

All ten pass (`Ran 10 tests ... OK`).

## 14. What I learned

`TotalCharges` taught me that missing values can hide behind the wrong dtype. The column had no `NaN` values at all, yet it was text with 11 blank strings. `isna()` alone missed them; converting to numeric with `errors="coerce"` made them visible.

The fix also had to follow what the column means. All 11 blanks had `tenure = 0`, so 0 was the right value, and a mean or median would have made up charges for customers who had never been billed. The `ValueError` guard keeps that assumption from turning into a silent guess on other data.

Fitting preprocessing on the training split only was new to me in practice, and it shaped the order of the pipeline: split first, then learn the categories and scaling statistics from train.

Encoding produced its own surprise. One-hot encoding the service columns created six copies of "no internet service" and one inverse of "no phone service". Removing them brought the feature count from 30 down to 23 without losing any information.

The outlier check needed context too. The high total charges among churners looked like outliers inside that group, but their tenure showed they were long-term customers. Keeping them was the right call.

Pandas did most of the day-to-day work: grouped means, crosstabs, quantiles, reshaping for plots. NumPy was useful underneath for array operations and is the natural next step once the data is numeric.

Put together, the task gave me a checklist I can repeat on other datasets: inspect, clean, handle missing values, explore, check outliers, select features, split, encode, scale, and test each step.

---

*GitHub repository: https://github.com/GOJOTANJIRO/telco-churn-preprocessing*

*Prepared for the AI Pioneers Internship, Machine Learning Internship, Week 1.*
