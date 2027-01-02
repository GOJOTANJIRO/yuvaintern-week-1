# Week 2 Task Report: Supervised Machine Learning Models

**AI Pioneers Internship, Machine Learning Internship**

**Task:** Week 2: Supervised Machine Learning Models  
**Dataset:** IBM Telco Customer Churn  
**Date:** 2 January 2027

---

## 1. Objective

For the Week 2 task I had to train at least two supervised learning models with scikit-learn, evaluate them with the right metrics, and compare how they perform. The task lists Linear Regression, Logistic Regression, Decision Trees, Random Forest and K-Nearest Neighbours, so I built two small experiments on the same cleaned Telco Customer Churn data from Week 1.

The first experiment predicts `Churn`, which is a Yes/No target, so it is a classification problem. I trained four classifiers: Logistic Regression, a Decision Tree, a Random Forest and K-Nearest Neighbours. The second experiment predicts `MonthlyCharges` in dollars, which is a continuous number, so I trained Linear Regression, a Decision Tree Regressor and a Random Forest Regressor. This let me cover every algorithm named in the task and use the evaluation metrics that fit each type of target, instead of forcing Linear Regression onto a binary label.

Everything runs with `python week2/run_week2.py` from the repository root. All numbers in this report come from that run and are also stored in `week2/outputs/summary.json`.

## 2. Data and setup

I reused the Week 1 cleaning, encoding and scaling code so both weeks produce the same processed tables:

| Item | Detail |
|---|---|
| Raw data | 7,043 customers × 21 columns, IBM Telco Customer Churn |
| Cleaning | Strip whitespace, convert `TotalCharges` to numeric, fill the 11 blank values as 0, drop duplicates |
| Split | 80/20 stratified on `Churn`, `random_state=42`: 5,634 train rows, 1,409 test rows |
| Leakage control | Every encoder and scaler is fitted on the training rows only, then applied to the test rows |

For classification, the features are the same 23 numeric columns as Week 1: three scaled numeric features (`tenure`, `MonthlyCharges`, `TotalCharges`) and 20 binary or one-hot columns. For regression, the target is `MonthlyCharges`. I removed `MonthlyCharges` and `TotalCharges` from the feature list, because `TotalCharges` is built from monthly charges and tenure and would leak the answer. That leaves 21 features (the 20 binary/one-hot columns plus `tenure`, scaled on the training split). `customerID` and `Churn` are not used as regression features.

The test set is only used once, at the end of each experiment, to report the final scores. Hyperparameters were chosen with five-fold cross-validation on the training split, looking at ROC-AUC for the classifiers and R² for the regressors. The final configuration for each model is listed in the table below.

| Model | Task | Main settings |
|---|---|---|
| Logistic Regression | Classification | `max_iter=2000`, `class_weight="balanced"` |
| Decision Tree | Classification | `max_depth=5`, `class_weight="balanced"` |
| Random Forest | Classification | `n_estimators=300`, `min_samples_leaf=10`, `class_weight="balanced"` |
| K-Nearest Neighbours | Classification | `n_neighbors=45`, `weights="distance"` |
| Linear Regression | Regression | Ordinary least squares, default settings |
| Decision Tree Regressor | Regression | `max_depth=6` |
| Random Forest Regressor | Regression | `n_estimators=300`, `min_samples_leaf=2` |

For the classifiers, `class_weight="balanced"` makes the model pay more attention to churners, because only 26.54% of customers churn. Without it, a model can score well on accuracy by almost always predicting "No", which is not useful if the goal is to find customers who are about to leave.

## 3. Metrics used

For classification I report five numbers:

- **Accuracy**: share of all predictions that were correct.
- **Precision**: of the customers predicted to churn, how many actually churned.
- **Recall**: of the customers who actually churned, how many were caught.
- **F1**: the harmonic mean of precision and recall.
- **ROC-AUC**: how well the predicted probabilities rank churners above non-churners, across all thresholds.

For regression I report three numbers:

- **MAE** (mean absolute error): the average dollar gap between predicted and actual monthly charges.
- **RMSE** (root mean squared error): similar, but larger mistakes count more.
- **R²**: the share of the variance in monthly charges explained by the model, where 1.0 is perfect and 0 means no better than always predicting the mean.

I also show two baselines so the scores have something to be compared against. A classifier that always predicts "No churn" would get 73.46% accuracy on the test set. A regressor that always predicts the training mean monthly charge (64.93 dollars) would get an MAE of 25.85 and an R² of about 0.

## 4. Classification results: predicting churn

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | 5-fold CV AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.7402 | 0.5069 | 0.7861 | 0.6164 | 0.8419 | 0.8459 ± 0.0124 |
| Decision Tree | 0.7346 | 0.5000 | 0.8075 | 0.6176 | 0.8308 | 0.8238 ± 0.0079 |
| Random Forest | 0.7566 | 0.5275 | 0.7941 | 0.6339 | 0.8455 | 0.8475 ± 0.0115 |
| KNN (k=45) | 0.7814 | 0.5965 | 0.5455 | 0.5698 | 0.8189 | 0.8248 ± 0.0128 |

The cross-validation scores on the training split line up closely with the test scores for every model, which is a good sign that the models are not overfit and that the test split is a fair check.

![Confusion matrices on the test set](../outputs/plots/01_confusion_matrices.png)

The confusion matrices show where the trade-off sits. KNN has the highest accuracy (0.7814) and the best precision (0.5965), but it only catches 204 of the 374 churners, so its recall is 0.5455 and its F1 is the lowest of the four. It is conservative: it misses a lot of customers who leave. The Decision Tree is the opposite. It catches 302 of 374 churners (recall 0.8075), but it also flags 302 customers who stay, so its precision sits at exactly 0.50 and its accuracy equals the majority-class baseline.

Random Forest gives the best balance. It has the highest F1 (0.6339) and the highest ROC-AUC (0.8455 and 0.8475 in cross-validation), with recall 0.7941 and precision 0.5275. Logistic Regression is almost as good on ROC-AUC (0.8419) and recall (0.7861), and it is the simplest model to explain, so it makes a strong baseline for this dataset.

![ROC curves on the test set](../outputs/plots/02_roc_curves.png)

The ROC curves tell the same story as the AUC column. All four models sit well above the diagonal random-guess line. Random Forest and Logistic Regression are closest to the top-left corner, the Decision Tree is slightly below them, and KNN falls behind at higher recall levels because its probabilities are less well spread. The heatmap below puts the metric columns side by side.

![Classification metrics on the test set](../outputs/plots/03_classification_comparison.png)

### What the models are using

![Top 12 features: Random Forest importance and Logistic Regression coefficients](../outputs/plots/04_feature_importance.png)

Both interpretable models point at the same handful of features. In the Random Forest, the five most important features are `tenure` (0.181), `Contract_Two year` (0.132), `TotalCharges` (0.127), `MonthlyCharges` (0.111) and `InternetService_Fiber optic` (0.108). Together they account for almost two thirds of the total importance. In the Logistic Regression, the largest coefficients are `Contract_Two year` (−1.42), `tenure` (−1.16), `InternetService_No` (−1.11) and `InternetService_Fiber optic` (+1.08). Because the features are standardised, the sign tells the direction: longer tenure, two-year contracts, one-year contracts and no internet service all push the churn probability down, while fibre-optic internet, electronic-check payment and paperless billing push it up. This matches the correlations I found in Week 1, which is reassuring.

One thing worth noting about Logistic Regression: `TotalCharges` has a positive coefficient (+0.49) while `MonthlyCharges` has a negative one (−0.37). That is not a contradiction. The two columns are strongly correlated (0.65), and once tenure is in the model, the remaining effect of total charges is mostly "this customer has been paying a lot relative to how long they have been here". The individual coefficient is hard to read on its own when features overlap like this, so I rely more on the Random Forest importance and the overall predictions than on a single coefficient.

## 5. Regression results: predicting monthly charges

| Model | MAE ($) | RMSE ($) | R² | 5-fold CV R² |
|---|---|---|---|---|
| Linear Regression | 0.78 | 1.01 | 0.9988 | 0.9988 ± 0.0001 |
| Decision Tree Regressor | 2.77 | 3.92 | 0.9828 | 0.9831 ± 0.0013 |
| Random Forest Regressor | 0.93 | 1.28 | 0.9982 | 0.9979 ± 0.0002 |
| Mean baseline | 25.85 | 29.90 | −0.0008 | — |

The scores are very high because monthly charges in this dataset are built from a price list: the internet service type plus the add-on services largely determine what a customer pays. The predictors include exactly those service columns, so the models are mostly reconstructing the price table from the features. That is why Linear Regression is already close to perfect and why the gap between the three models is small in R² terms but still visible in dollar errors.

![Regression predictions against actual monthly charges](../outputs/plots/05_regression_predicted_vs_actual.png)

Linear Regression wins on every regression metric: MAE $0.78, RMSE $1.01, R² 0.9988. Its predictions are not exact because some price differences depend on details the table does not fully capture (streaming and add-on combinations, discounts, and the fact that service prices are not perfectly additive across the encoded columns). The Random Forest Regressor is a close second with an average error of $0.93. The Decision Tree Regressor is clearly worse at $2.77 MAE and $3.92 RMSE. In the scatter plot the tree predictions form horizontal bands, because a tree can only output the mean of the training rows in its leaf, and with `max_depth=6` there are only so many leaves. It cannot produce prices it has not seen in a training leaf.

![Regression model comparison](../outputs/plots/06_regression_comparison.png)

![Residual plots on the test set](../outputs/plots/07_regression_residuals.png)

The residual plots show the same pattern from another angle. Linear Regression residuals are small and roughly symmetric around zero, with most errors within about ±2 dollars. Random Forest residuals are also balanced but spread a little wider, up to about ±6 dollars. Decision Tree residuals span about ±15 dollars and have the leaf-step structure visible in the predictions. None of the models shows a strong trend across the price range, so there is no obvious systematic bias at cheap or expensive plans.

The Random Forest importance for the regression confirms the price-list idea. `InternetService_Fiber optic` alone accounts for 0.620 of the importance, `InternetService_No` for 0.200, `StreamingMovies_Yes` for 0.064 and `StreamingTV_Yes` for 0.040. Everything else contributes very little. `tenure` and contract type barely matter for monthly charges, which is expected because they do not change the monthly price.

## 6. Comparing the models

Looking at both experiments together, the choice of model depends on what the business wants to do with the output.

If the goal is to find customers likely to churn and act before they leave, recall matters more than raw accuracy. The Decision Tree catches the most churners (recall 0.8075) but flags too many false alarms (precision 0.50). Random Forest keeps almost the same recall (0.7941) with better precision (0.5275) and the best F1 and AUC, so it is the best overall classifier of the four. Logistic Regression is a close second with a slightly lower AUC and the same practical recall, and its coefficients are easy to explain to a non-technical audience. KNN has the highest accuracy and precision but misses too many churners to be the first choice for retention work. The accuracy difference between KNN (0.7814) and Random Forest (0.7566) is mostly a difference in threshold behaviour, and the AUC ranking reverses it.

For predicting monthly charges, Linear Regression is the clear winner. It is the simplest model, it has the smallest errors, and it generalises with almost no variance across folds. The Random Forest is close enough for practical use, but it adds complexity for no gain here. The Decision Tree Regressor is the weakest and I would not use it for this target.

## 7. Checks

Six `unittest` checks cover the new Week 2 logic:

1. The classification split matches Week 1 (5,634 × 23 train, 1,409 × 23 test), columns match, target is binary and the test set has 374 churners.
2. The regression features exclude `MonthlyCharges`, `TotalCharges`, `customerID` and `Churn`, and `tenure` is scaled to mean 0 and standard deviation 1 on the training split.
3. The classification metric helper gives the expected accuracy, precision, recall, F1 and AUC on a small hand-checked example.
4. The regression metric helper gives the expected MAE, RMSE and R² on a small hand-checked example.
5. Every classifier returns valid scores in [0, 1], beats chance (AUC > 0.75) and produces confusion matrices that add up to the 1,409 test rows.
6. Every regressor beats the training-mean baseline with R² above 0.9.

All six pass (`Ran 6 tests ... OK`), and the Week 1 suite still reports `Ran 10 tests ... OK`.

## 8. What I learned

The biggest lesson was that accuracy on its own can be misleading with an imbalanced target. The Decision Tree matched the majority-class baseline on accuracy (0.7346), but its recall of 0.8075 shows it is actually finding churners, while KNN beat the baseline on accuracy and still missed most churners. Precision, recall, F1 and AUC together give a much more honest picture, and the confusion matrices make the trade-off visible immediately.

I also saw why the test set should stay untouched until the end. Choosing tree depth, leaf size and k with five-fold cross-validation on the training split gave test scores that matched the cross-validation scores within a point or two. If I had tuned those settings on the test set, the final numbers would have been optimistic.

The regression experiment showed that a very high R² does not always mean a hard problem was solved. Monthly charges were predictable because the features include the price components, not because the models learned something deep. Looking at the feature importance made that obvious. It also showed me why a single tree produces step-shaped predictions while an ensemble smooths them out.

Finally, the two experiments made clear that different targets need different metrics and different baselines. Accuracy and AUC made sense for churn, while MAE, RMSE and R² were needed for monthly charges, and a baseline (majority class or training mean) was the easiest way to check that a model was actually adding value.

---

*GitHub repository: https://github.com/GOJOTANJIRO/yuvaintern-week-1*

*Prepared for the AI Pioneers Internship, Machine Learning Internship, Week 2.*
