# House Price Prediction using Simple Linear Regression

A machine learning project that predicts house prices from the Boston Housing dataset using Simple Linear Regression in Python. Developed as part of the Horizon Intern Data Science Internship Program.

---

## What This Project Does

This notebook walks through a complete ML pipeline — from loading a dataset to making custom predictions — using just **one feature** and **one algorithm**. The goal is to keep things simple and understand each step clearly.

The model takes the percentage of lower-status population in a neighbourhood (`lstat`) as input and predicts the median house price (`medv`) in thousands of dollars.

---

## Dataset

**File:** `housing.csv`  
**Source:** Boston Housing Dataset  
**Size:** 506 rows × 14 columns, no missing values

| Column | Description |
|--------|-------------|
| `crim` | Per-capita crime rate by town |
| `zn` | Proportion of residential land zoned for large lots |
| `indus` | Proportion of non-retail business acres |
| `chas` | Charles River dummy variable (1 = bounds river, 0 = otherwise) |
| `nox` | Nitrogen oxide concentration (air pollution proxy) |
| `rm` | Average number of rooms per dwelling |
| `age` | Proportion of owner-occupied units built before 1940 |
| `dis` | Weighted distance to employment centres |
| `rad` | Index of accessibility to radial highways |
| `tax` | Property tax rate per $10,000 |
| `ptratio` | Pupil-teacher ratio by town |
| `b` | Proportion of Black residents |
| `lstat` | % lower-status population |
| **`medv`** | **Median house value in $1000s (target variable)** |

---

## How It Works

### Algorithm

**Simple Linear Regression** fits a straight line between one input feature and the target:

```
medv = β₀ + β₁ × lstat
```

The model learns the intercept (β₀) and slope (β₁) by minimising the sum of squared residuals between actual and predicted house prices.

### Feature Selection

Before training, Pearson correlation coefficients were computed between each feature and `medv`. `lstat` came out on top with a correlation of **0.74**, making it the strongest single predictor. This also makes intuitive sense — neighbourhoods with a higher concentration of lower-income residents tend to have lower house prices.

| Rank | Feature | Correlation with medv |
|------|---------|----------------------|
| 1 | `lstat` | 0.738 |
| 2 | `rm` | 0.695 |
| 3 | `ptratio` | 0.508 |

### Pipeline Steps

1. Load `housing.csv` into a pandas DataFrame
2. Explore the dataset (shape, types, missing values, statistics)
3. Visualise feature correlations with a bar chart
4. Select `lstat` as the single input feature
5. Split data — 80% training, 20% testing (`random_state=42`)
6. Train `LinearRegression` from scikit-learn on the training set
7. Predict on the test set
8. Evaluate using MAE, MSE, RMSE, and R²
9. Plot the regression line over the test data
10. Compare actual vs. predicted prices
11. Run custom predictions for new hypothetical inputs

---

## Visualisations Generated

- `feature_correlation.png` — Bar chart of each feature's absolute correlation with `medv`
- `lstat_vs_medv.png` — Scatter plot of `lstat` vs `medv` on the full dataset
- `regression_line.png` — Test data scatter plot with the fitted regression line and equation annotation
- `actual_vs_predicted.png` — Scatter plot comparing actual vs. predicted prices against the perfect-prediction diagonal

---

## Project Structure

```
├── House_Price_Prediction_SLR.ipynb   # Main notebook
├── housing.csv                        # Boston Housing dataset
└── README.md
```

---

## Requirements

```
pandas
numpy
matplotlib
scikit-learn
```

Install with:

```bash
pip install pandas numpy matplotlib scikit-learn
```

---

## Running the Notebook

1. Clone or download this repository
2. Make sure `housing.csv` is in the same directory as the notebook
3. Open the notebook in Jupyter:

```bash
jupyter notebook House Price Prediction.ipynb
```

4. Run all cells in order (`Kernel → Restart & Run All`)

---

## Sample Custom Predictions

The notebook includes a section that predicts house prices for custom `lstat` values:

| lstat (%) | Predicted House Price ($1000s) |
|------------|------------------------------|
| 5 | 29.5 |
| 10 | 24.0 |
| 15 | 18.5 |
| 20 | 13.0 |
| 25 | 7.5 |

---

## Limitations and Future Work

This project deliberately uses only one feature and one algorithm to keep the focus on fundamentals. Obvious next steps to improve it:

- **Multiple Linear Regression** — use all 13 features instead of just `lstat`
- **Polynomial Regression** — the scatter plot shows a slight curve, suggesting a non-linear relationship
- **Random Forest / Gradient Boosting** — ensemble models would likely reduce prediction error significantly
- **Cross-validation** — use k-fold CV instead of a single train-test split for a more reliable R² estimate

---

## Project Info

| Field | Detail |
|-------|--------|
| Student | P. Vishwanath |
| Organization | Horizon Intern |
| Domain | Data Science / Machine Learning |