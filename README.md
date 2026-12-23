# Predicting At-Risk Students: Logistic Regression vs. kNN with Implausible Records

A group project for CS407 (Principles of Machine Learning). We had a week to build it, working as Group 3 (OMAC). We predict which students need academic support (`Risk = 1`) from 10 numeric study-habit predictors. Then we look at what happens to two very different models when 8% of the records hold impossible values.

The data is a synthetic dataset from the course: 1,000 students on a fixed 750/250 train/test split, with 37% at risk.

## Main finding: implausible records change the scaler, and the scaler changes kNN

The same 80 records (8%) are implausible on five predictors at once: GPA above 4.0 (up to 7.94), 45–85 study hours, 160–294 minute commutes, 12–20 cups of caffeine, and 1 or 15–18 hours of sleep. The assignment required keeping them, so we measured their effect instead of removing them.

- **StandardScaler shrinks real differences.** The extreme values inflate each predictor's standard deviation, so after scaling, typical students on `Hours_Studied` spread over only 0.20 units instead of about 1. kNN's distance mostly ignores those predictors. In one example, a 10-hour gap in study time made up 0.8% of the distance between two students.
- **RobustScaler fixes that for typical students but amplifies the extremes.** It scales by the IQR, which the outliers don't distort, and that same 10-hour gap rose to 10.4% of the distance. At k=5, test balanced accuracy went from 0.709 to 0.743. Balanced accuracy on the 20 flagged test students dropped from 0.750 to 0.583, though.
- **The flagged records form their own neighborhood.** Under both scalers, typical test students had 0% flagged neighbors and flagged students had 100%.
- **Logistic regression barely cared about the scaler** (test AUC 0.866 vs. 0.868), but its coefficients did. `Commute_Minutes` got the largest coefficient (odds ratio 3.09) even though it barely relates to risk among typical students (r = 0.064). Refit without the extreme rows, its coefficient drops from +1.13 to +0.22.

## Model comparison (test set, threshold 0.50)

| Model | Accuracy | Balanced acc. | Precision | Recall | F1 | ROC AUC | Avg. precision |
|---|---|---|---|---|---|---|---|
| Majority baseline | 0.656 | 0.500 | 0.000 | 0.000 | 0.000 | 0.500 | 0.344 |
| Scaled logistic regression | 0.784 | 0.744 | 0.716 | 0.616 | 0.662 | **0.866** | **0.815** |
| Scaled kNN (k=5) | 0.756 | 0.709 | 0.676 | 0.558 | 0.611 | 0.815 | 0.656 |
| Scaled kNN (k=9, tuned) | 0.788 | **0.747** | 0.726 | 0.616 | 0.667 | 0.830 | 0.700 |

Logistic regression ranks students best (highest ROC AUC and average precision). At the 0.50 threshold it matches the tuned kNN's balanced accuracy, and its coefficients make it interpretable.

## Method

- A majority-class baseline, scaled logistic regression, and scaled kNN, each preprocessed inside a scikit-learn `Pipeline` so the scaling is learned from training folds only.
- k was tuned over {3, 5, 9, 15, 25} with `StratifiedKFold(5, shuffle=True, random_state=407)` on the training rows only, selecting by mean balanced accuracy. The test set was used once, at the end.
- Evaluation covers confusion matrices, ROC and precision–recall curves, held-out permutation importance, and standardized coefficients and odds ratios.
- The scaler investigation repeats the kNN workflow with `RobustScaler` and splits test results into typical and flagged students as a diagnostic.

## Limitations

- The test set is a single fixed split of 250 rows, and only 20 of them are flagged. Differences of about 0.01 in balanced accuracy come down to a handful of students.
- The five implausibility rules are our own judgment.
- We did not test correcting the extreme values (for example, treating them as missing and imputing inside the pipeline), because the assignment required keeping them.
- The associations are not causal. A large commute coefficient does not mean commuting causes risk.

## Run it

```bash
uv venv
uv pip install -r requirements.txt
source .venv/bin/activate
jupyter notebook at_risk_students_logreg_knn.ipynb
```

The course dataset is not included in this repository. You can read the saved results and plots in the notebook without it, but rerunning requires `synthetic_classification_group_3.csv` in the same folder.
