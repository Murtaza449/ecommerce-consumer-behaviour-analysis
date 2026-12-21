# E-Commerce Consumer Behaviour Analysis

An end-to-end data science project in Python: cleaning a messy real-world-style dataset, exploring it visually, and building and evaluating machine learning models to predict customer spending, discount use and shipping preference.

**Tools:** Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, Jupyter

## Dataset

The Ecommerce Consumer Behaviour Analysis dataset has 902 training records and a separate 100-record test set, with 27 columns covering customer demographics (age, income, education), purchase behaviour (amount, frequency, category, channel), loyalty, product feedback and decision-making (research time, time to decision, purchase intent).

## Project structure

| Module | What it covers |
|---|---|
| 1. Data cleaning | Missing values, duplicates, wrong formats, invalid categories, outliers |
| 2. Visualisation | Distributions, correlations, group comparisons, monthly trends |
| 3. Modelling | Regression, binary and multi-class classification, PCA |
| 4. Summary | Findings, conclusions and limitations |

## Key steps and findings

**Data cleaning (902 → 891 rows)**
- Found a parsing trap: pandas reads the text `"None"` as a missing value by default, which made 450+ valid answers in two columns look missing. Fixed by reloading with `keep_default_na=False`.
- Removed 5 rows with missing values, 2 duplicates, 2 invalid entries and 2 extreme outliers (2.5×IQR rule).
- Converted currency text (e.g. `"$8,147.09"`) to numbers, booleans to 0/1 and dates to datetime.
- Repaired a product category that a comma in its name had split into two.

**Exploration**
- Variables are almost uniformly distributed and categories are evenly balanced.
- Every correlation between numeric variables is below 0.1 in absolute value.
- Even intuitive links are missing: "Very Sensitive" customers used discounts 53% of the time vs 49% for "Not Sensitive".

**Modelling** (5-fold cross-validation, evaluated on the held-out test set)

| Target | Model | CV score | Test score | Baseline |
|---|---|---|---|---|
| Purchase amount (regression) | Linear Regression | R² = −0.07 | R² = −0.09 | R² ≈ −0.03 |
| Discount used (binary) | Naive Bayes / Random Forest | 47% / 49% | 46% / 49% | 53% |
| Shipping preference (3 classes) | Naive Bayes / Random Forest | 32% / 37% | 35% / 41% | 43% |

PCA needed 51 of 68 components to keep 90% of the variance, and models trained on PCA components performed the same as on the full feature set.

## Conclusion

No model clearly beat a simple baseline. The near-uniform distributions, balanced categories and near-zero correlations indicate the dataset is likely synthetic, so its features carry little predictive signal. The project shows why exploratory analysis should set expectations before modelling, and why models need to be compared against a baseline instead of judged on accuracy alone.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook ecommerce_consumer_behaviour.ipynb
```

Keep the CSV files in the same folder as the notebook.
