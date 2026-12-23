<h1 align="center">Team Analytics Avengers</h1>

# Employee Attrition Prediction Using Ensemble Techniques

A supervised binary classification project that predicts employee turnover (`Attrition`: `Yes` / `No`) using tree-based ensemble models—focusing on **Gradient Boosting** (`GradientBoostingClassifier`) alongside **Random Forest** (`RandomForestClassifier`), **AdaBoost** (`AdaBoostClassifier`), and **XGBoost** (`XGBClassifier`).

## Problem Definition

Employee turnover incurs high costs across recruitment, onboarding, and lost institutional knowledge. By analyzing historical demographic, workplace, financial, and satisfaction attributes, management can shift from reactive hiring to proactive retention strategies.

## Concepts Used

- **Supervised Binary Classification**: Predicting `1` (`Attrition = Yes`) vs `0` (`Attrition = No`).
- **Gradient Boosting (Sequential Ensemble)**: Fitting decision trees sequentially to the pseudo-residuals of preceding learners.
- **Comparative Ensemble Modeling**: Benchmarking Gradient Boosting, Random Forest, AdaBoost, and XGBoost on the same stratified split.
- **Exploratory Data Analysis (EDA)**: Profiling demographic, workplace/tenure, satisfaction, and compensation distributions.
- **Feature Engineering & Preprocessing**: Dropping static/identifier columns (`EmployeeCount`, `EmployeeNumber`, `StandardHours`, `Over18`), one-hot encoding categorical attributes, stratified train/test splitting, and `StandardScaler` normalization.

## Tech Stack

- **Language**: Python
- **Data Manipulation & Analysis**: `pandas`, `numpy`
- **Data Visualization**: `matplotlib`, `seaborn`
- **Machine Learning**: `scikit-learn` (`GradientBoostingClassifier`, `RandomForestClassifier`, `AdaBoostClassifier`, `train_test_split`, `StandardScaler`, classification metrics), `xgboost` (`XGBClassifier`)
- **Environment**: Jupyter Notebook / Google Colab

## Project Structure

```text
.
├── employee_attrition.csv                 # HR attrition dataset (1,470 rows x 35 columns)
├── employee_attrition_prediction.ipynb    # Executed notebook with EDA, modeling & benchmarks
├── requirements.txt                       # Python dependencies
├── .gitignore
└── README.md
```

## Implementation Workflow

1. **Import Libraries & Dataset**: Load `employee_attrition.csv` (`1,470` records, `0` missing values, `16.12%` attrition rate).
2. **Exploratory Data Analysis**: Inspect class balance, verify zero-variance/identifier columns, and visualize high-risk turnover signals across demographics, tenure, satisfaction, and compensation.
3. **Preprocessing**: Drop `EmployeeCount`, `EmployeeNumber`, `StandardHours`, and `Over18`; map `Attrition` to `1`/`0`; one-hot encode categorical columns (`44` features); split 80/20 stratified (`1,176` train / `294` test); scale features with `StandardScaler` fit on training data.
4. **Model Training & Benchmarking**: Train and evaluate all four ensemble classifiers on the unseen test set.

## Model Benchmark Results

Evaluated on the stratified test set (`294` samples):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | 0.8299 | 0.3636 | 0.0851 | 0.1379 | **0.8041** |
| **Gradient Boosting** | 0.8435 | 0.5263 | 0.2128 | 0.3030 | 0.7964 |
| **AdaBoost** | **0.8537** | 0.6111 | **0.2340** | **0.3385** | 0.7962 |
| **XGBoost** | **0.8537** | **0.6250** | 0.2128 | 0.3175 | 0.7952 |

### Top Attrition Predictors (`GradientBoostingClassifier`)

1. `MonthlyIncome` (`0.1109`)
2. `Age` (`0.0962`)
3. `OverTime_Yes` (`0.0816`)
4. `TotalWorkingYears` (`0.0781`)
5. `NumCompaniesWorked` (`0.0504`)

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook employee_attrition_prediction.ipynb
```
