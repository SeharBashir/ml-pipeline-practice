# ML Pipeline Practice — Titanic Survival Prediction

A hands-on, end-to-end walkthrough of the classic machine learning workflow, built as a single annotated Jupyter notebook. Every stage is implemented and explained with the Titanic dataset: real, messy, small enough to move fast.

## What's inside

`ml_pipeline_walkthrough.ipynb` covers:

1. **Data loading** — pulling the dataset, dropping leaky/redundant columns
2. **Exploratory Data Analysis (EDA)** — missing values, target balance, survival rate by sex/class, age distribution, correlations
3. **Feature engineering** — `family_size`, `is_alone`, `fare_per_person`
4. **Train/test split** — done before preprocessing to avoid data leakage
5. **Preprocessing pipeline** — median imputation + scaling for numeric features, most-frequent imputation + one-hot encoding for categorical features, all via `ColumnTransformer`
6. **Feature selection** — `SelectKBest` with an ANOVA F-test
7. **Model training** — Logistic Regression and Random Forest
8. **Evaluation** — accuracy, precision, recall, F1, ROC-AUC, confusion matrix, ROC curve comparison
9. **Cross-validation** — 5-fold CV for a stable performance estimate
10. **Hyperparameter tuning** — `GridSearchCV` over tree depth and estimator count
11. **Feature importance** — inspecting what the final tuned model actually relies on

## Results

The tuned Random Forest reaches roughly **80% accuracy** and **0.84 ROC-AUC** on held-out test data. Feature importance confirms what the EDA suggests: sex and fare-related features dominate the prediction.

## Getting started

**Requirements:**
```bash
pip install pandas numpy scikit-learn seaborn matplotlib ipykernel
```

**Run it:**
1. Clone this repo
2. Open `ml_pipeline_walkthrough.ipynb` in VS Code or Jupyter
3. Select a Python kernel with the packages above installed
4. Run all cells top to bottom

