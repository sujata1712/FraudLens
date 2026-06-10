# --------------------------------------------Import Libraries--------------------------------------------
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report, confusion_matrix

import warnings
warnings.filterwarnings("ignore")

os.makedirs("../models", exist_ok=True)
print("All libraries imported and directories created.")
print("=" * 50)
# --------------------------------------------Load dataset--------------------------------------------
df = pd.read_csv("../data/AIML Dataset.csv")
print(f"Dataset loaded with shape: {df.shape}\n")

# --------------------------------------------Show few rows--------------------------------------------
print(f"The first few rows of the dataset are:\n{df.head()}\n")
print("=" * 50)

# --------------------------------------------Clean Data--------------------------------------------
df.dropna(inplace=True)
df.drop_duplicates(inplace=True)

# --------------------------------------------Feature Engineering--------------------------------------------
df['balanceDiffOrig'] = df["oldbalanceOrg"] - df["newbalanceOrig"]
df["balanceDiffDest"] = df["newbalanceDest"] - df["oldbalanceDest"]
df.drop(columns=["nameOrig", "nameDest", "isFlaggedFraud"], inplace=True)
df = pd.get_dummies(df, columns=["type"], drop_first=True, dtype=int)

# --------------------------------------------Split features and target--------------------------------------------
X = df.drop("isFraud", axis=1)
y = df["isFraud"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("Training Samples:", X_train.shape[0])
print("Testing Samples:", X_test.shape[0])

# --------------------------------------------Feature Scaling--------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# --------------------------------------------Handle Imbalanced Data with SMOTE--------------------------------------------
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)

print("\nClass Distribution After SMOTE:\n", y_train_smote.value_counts())
print("=" * 50)
# --------------------------------------------Train Model(LightGBM)--------------------------------------------
lgbm = LGBMClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=-1)
lgbm.fit(X_train_smote, y_train_smote)
print("LightGBM training completed.")
print("=" * 50)

# --------------------------------------------Evaluate--------------------------------------------
y_pred = lgbm.predict(X_test_scaled)

print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"F1 Score: {f1_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall: {recall_score(y_test, y_pred):.4f}")

print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

cv_scores = cross_val_score(lgbm, X_train_smote, y_train_smote, cv=5, scoring="f1")
print(f"\nCV F1 Score: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print("=" * 50)
# --------------------------------------------Save--------------------------------------------
joblib.dump(lgbm, "../models/best_fraud_detection_model.pkl")
joblib.dump(scaler, "../models/feature_scaler.pkl")
joblib.dump(list(X.columns), "../models/feature_columns.pkl")
print("\nModel, scaler and feature columns saved.")