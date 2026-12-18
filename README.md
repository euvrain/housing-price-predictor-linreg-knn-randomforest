# House Price Prediction: Linear Regression vs KNN vs Random Forest

**Predicts Ames, Iowa house sale prices from the Kaggle House Prices data and compares three scikit-learn models on a held-out validation split.**

Midterm project for Introduction to Machine Learning (Spring 2026).

## Data

- **Source:** [Kaggle: House Prices, Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data), `train.csv` only
- **Size:** 1,460 houses, 81 columns (79 features, `Id`, `SalePrice`). 2 outliers removed, leaving 1,458.
- **Target:** `SalePrice`, log-transformed (`log1p`) for training
- The data is not included in this repo. Kaggle requires a free account to download it.

## Method

1. Fill missing values (most NaNs mean "the house doesn't have this", like no pool) and remove 2 outliers
2. Add 5 features: `TotalSF`, `TotalBathrooms`, `HouseAge`, `OverallScore` (quality x condition), and `HasGarage` / `HasPool` / `Has2ndFloor` flags
3. Keep the top 10 features by random forest importance
4. 80/20 train/validation split (`random_state=42`): 1,166 train, 292 validation
5. Tune on the training set with 5-fold cross-validation (KNN: K from 2 to 25. Random forest: 50/100/200 trees, max depth None/10/20), then score once on validation

## Results

Validation set (292 houses), from the saved notebook outputs:

| Model | RMSE (log) | R² | RMSE ($, approx.) | 5-fold CV RMSE (log) |
|---|---:|---:|---:|---:|
| Linear Regression | **0.1466** | **0.8725** | **$24,028** | 0.1387 |
| Random Forest (200 trees) | 0.1476 | 0.8707 | $24,481 | **0.1381** |
| KNN (K = 11) | 0.1604 | 0.8474 | $26,405 | not yet computed |

**Takeaway:** Linear Regression and Random Forest are nearly tied. Linear Regression is slightly better on validation and Random Forest slightly better in cross-validation. KNN is clearly behind.

**Caveat:** the top 10 features were chosen with a random forest fit on all 1,458 rows before the split, so validation rows influenced feature selection and the scores may be slightly optimistic.

## How to run

```bash
git clone https://github.com/euvrain/housing-price-predictor-linreg-knn-randomforest.git
cd housing-price-predictor-linreg-knn-randomforest
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
mkdir data   # put Kaggle's train.csv here: data/train.csv
```

- **Notebook:** `jupyter notebook midterm_project_spring2026.ipynb`, then Run All (under a minute).
- **Streamlit app:** `streamlit run midterm_project_spring2026.py`, then upload `train.csv` in the browser. The app runs the same pipeline step by step.

## Project structure

```
midterm_project_spring2026.ipynb   main notebook (EDA, features, models, results)
midterm_project_spring2026.py      Streamlit app version of the notebook
midterm_project_spring2026.html    notebook export (HTML)
midterm_project_spring2026.pdf     notebook export (PDF)
requirements.txt                   pinned Python packages
.devcontainer/                     GitHub Codespaces setup (starts the Streamlit app)
data/train.csv                     Kaggle data (not committed)
```
