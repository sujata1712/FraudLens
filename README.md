# 🛡️ FraudLens: End-to-End Financial Fraud Detection & Behavioral Analytics

## Overview

FraudLens is an end-to-end machine learning project designed to detect fraudulent financial transactions using advanced classification models and behavioral analytics.

The project combines:

- Exploratory Data Analysis (EDA)
- Feature Engineering
- Imbalanced Data Handling (SMOTE)
- Machine Learning Model Comparison
- LightGBM Fraud Detection Model
- Interactive Streamlit Web Application
- Power BI Executive Dashboard

---

## Business Problem

Financial fraud causes significant losses to banks and payment platforms every year.

The objective of this project is to build an intelligent fraud detection system capable of identifying suspicious transactions while minimizing false positives and false negatives.

---

## Dataset

**Source:** [Kaggle — Fraud Detection Dataset](https://www.kaggle.com/datasets/amanalisiddiqui/fraud-detection-dataset)

| Characteristic | Value |
|---|---|
| Total Transactions | 6.3 Million+ |
| Fraud Cases | ~8,200 |
| Fraud Rate | ~0.13% |
| Problem Type | Highly Imbalanced Binary Classification |

### Features

| Feature | Description |
|---|---|
| step | Time step (hour of simulation) |
| type | Transaction type |
| amount | Transaction amount |
| oldbalanceOrg | Sender balance before transaction |
| newbalanceOrig | Sender balance after transaction |
| oldbalanceDest | Receiver balance before transaction |
| newbalanceDest | Receiver balance after transaction |
| isFraud | Target variable |

---

## Project Structure

```text
FraudLens/
│
├── data/
│   └── AIML Dataset.csv
│
├── models/
│   ├── best_fraud_detection_model.pkl
│   ├── feature_scaler.pkl
│   └── feature_columns.pkl
│
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_model_building_and_evaluation.ipynb
│   └── plots/
│
├── results/
│   ├── model_scores.csv
│   ├── feature_importance.csv
│   ├── confusion_matrix_lgbm.png
│   ├── feature_importance_lgbm.png
│   ├── model_performance_comparison.png
│   └── roc_curve_comparison.png
│
├── src/
│   ├── preprocess.py
│   └── train.py
│
├── app.py
├── FraudLens_Dashboard.pbix
├── .gitignore
├── .python-version
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Exploratory Data Analysis

### Key Findings

- No missing values or duplicate records
- Severe class imbalance (~0.13% fraud)
- Fraud concentrated exclusively in **TRANSFER** and **CASH_OUT** transaction types
- Fraudulent transactions generally involve larger amounts
- Balance-related variables strongly influence fraud detection

---

## Feature Engineering

Two additional features were created:

```python
balanceDiffOrig = oldbalanceOrg - newbalanceOrig
balanceDiffDest = newbalanceDest - oldbalanceDest
```

These features capture account-drain behaviour and significantly improved model performance.

---

## Machine Learning Pipeline

### Data Preprocessing

- Removed identifier columns (`nameOrig`, `nameDest`, `isFlaggedFraud`)
- One-Hot Encoding for transaction type
- Standard Scaling
- Train/Test Split (80/20, stratified)
- SMOTE Oversampling on training set

### Models Evaluated

1. Logistic Regression
2. Random Forest
3. XGBoost
4. LightGBM

---

## Model Performance

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|---|---|---|---|---|---|
| Logistic Regression | 95.01% | 2.44% | 96.29% | 4.75% | 98.12% |
| Random Forest | 99.89% | 100.00% | 12.60% | 22.38% | 97.84% |
| XGBoost | 99.72% | 31.37% | 98.05% | 47.53% | 99.95% |
| **LightGBM** | **99.94%** | **86.79%** | **99.45%** | **92.68%** | **99.97%** |

### Selected Model — LightGBM ✅

- Highest F1 Score and ROC AUC
- Strong Precision with near-perfect Recall
- Fast training and prediction speed
- Custom threshold (0.30) applied for deployment to maximise fraud capture

---

## Feature Importance

Top features driving fraud prediction:

1. `balanceDiffOrig`
2. `newbalanceOrig`
3. `amount`
4. `type_TRANSFER`
5. `type_PAYMENT`

---

## Power BI Dashboard

Executive dashboard for fraud monitoring and behavioral analytics.

**Dashboard includes:**
- Fraud KPIs
- Transaction Type Distribution
- Fraud Trend Analysis
- Fraud Exposure Monitoring
- Feature Importance Visualization
- Balance Drain Analysis

---

## Streamlit Application

Interactive web application for real-time single-transaction fraud prediction.

**Inputs:** Transaction type, amount, step, origin and destination balances

**Output:** Fraud prediction with probability score

---

## Technologies Used

| Category | Tools |
|---|---|
| Language | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-Learn, XGBoost, LightGBM, Imbalanced-Learn |
| Deployment | Streamlit |
| Business Intelligence | Power BI |

---

## Installation

```bash
git clone https://github.com/sujata1712/FraudLens.git
cd FraudLens
uv sync
```

## Run Streamlit App

```bash
streamlit run app.py
```

## Retrain Model

```bash
python src/train.py
```

---

## Saved Artifacts

| File | Description |
|---|---|
| `best_fraud_detection_model.pkl` | Trained LightGBM model |
| `feature_scaler.pkl` | StandardScaler fitted on training data |
| `feature_columns.pkl` | Feature column order for inference |

---

## Future Improvements

- SHAP Explainability
- Real-Time API Deployment (FastAPI)
- Docker Containerization
- Cloud Deployment (AWS / Azure)
- Automated Fraud Alert System

---

## License

This project is licensed under the [MIT License](LICENSE).

---

## Author

**[Sujata Sinhababu](https://github.com/sujata1712)** | [LinkedIn](https://www.linkedin.com/in/sujata-sinhababu-041705s/)
