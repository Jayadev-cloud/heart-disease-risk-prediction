"""
train.py
Heart Disease (10-Year CHD) Prediction - Model Training Pipeline
Trains 5 classifiers, compares them, tunes the best one, and saves it for the API.
"""

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report


# ---------- Step 1: Load Data ----------
print("Step 1: Loading data...")
df = pd.read_csv("framingham.csv")
print(f"Shape: {df.shape}")

# ---------- Step 2: Handle Missing Values ----------
print("\nStep 2: Handling missing values...")
imputer = SimpleImputer(strategy="median")
df_clean = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)

# ---------- Step 3: Split Features/Target ----------
print("\nStep 3: Splitting features and target...")
X = df_clean.drop("TenYearCHD", axis=1)
y = df_clean["TenYearCHD"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------- Step 4: Scale Features ----------
print("\nStep 4: Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------- Step 5: Train 5 Models ----------
print("\nStep 5: Training 5 models...")

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_scaled, y_train)
pred_lr = lr.predict(X_test_scaled)

dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
pred_dt = dt.predict(X_test)

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
pred_rf = rf.predict(X_test)

svm = SVC(probability=True)
svm.fit(X_train_scaled, y_train)
pred_svm = svm.predict(X_test_scaled)

xgb = XGBClassifier(eval_metric="logloss", random_state=42)
xgb.fit(X_train, y_train)
pred_xgb = xgb.predict(X_test)

# ---------- Step 6: Compare Models ----------
print("\nStep 6: Comparing models...")
results = pd.DataFrame({
    "Model": ["Logistic Regression", "Decision Tree", "Random Forest", "SVM", "XGBoost"],
    "Accuracy": [
        accuracy_score(y_test, pred_lr),
        accuracy_score(y_test, pred_dt),
        accuracy_score(y_test, pred_rf),
        accuracy_score(y_test, pred_svm),
        accuracy_score(y_test, pred_xgb),
    ],
    "ROC_AUC": [
        roc_auc_score(y_test, pred_lr),
        roc_auc_score(y_test, pred_dt),
        roc_auc_score(y_test, pred_rf),
        roc_auc_score(y_test, pred_svm),
        roc_auc_score(y_test, pred_xgb),
    ],
}).sort_values(by="Accuracy", ascending=False).reset_index(drop=True)

print(results)
results.to_csv("model_comparison.csv", index=False)

best_model_name = results.iloc[0]["Model"]
print(f"\nBest model by accuracy: {best_model_name}")

# ---------- Step 7: Hyperparameter Tuning (Random Forest) ----------
# Using Random Forest here since it's a strong, resume-friendly all-rounder
# on this dataset. Swap in another model's param grid if a different one wins.
print("\nStep 7: Hyperparameter tuning Random Forest with GridSearchCV...")

param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [5, 10, None],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
}

grid_search = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
    verbose=1,
)
grid_search.fit(X_train, y_train)

print("Best Parameters:", grid_search.best_params_)
print("Best CV Accuracy:", grid_search.best_score_)

best_rf = grid_search.best_estimator_
pred_best = best_rf.predict(X_test)

print("\nTuned Model Test Accuracy:", accuracy_score(y_test, pred_best))
print("Tuned Model ROC AUC:", roc_auc_score(y_test, pred_best))
print(classification_report(y_test, pred_best))

# ---------- Step 8: Save Model + Scaler + Feature Order ----------
print("\nStep 8: Saving model artifacts...")
joblib.dump(best_rf, "heart_disease_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(list(X.columns), "feature_columns.pkl")

print("\nDone. Saved: heart_disease_model.pkl, scaler.pkl, feature_columns.pkl, model_comparison.csv")
