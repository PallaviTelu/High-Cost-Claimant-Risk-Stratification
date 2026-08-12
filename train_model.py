import sqlite3
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score, classification_report, precision_recall_curve
import xgboost as xgb
import shap
import joblib

conn = sqlite3.connect("claims.db")
df = pd.read_sql("SELECT * FROM patient_year_panel", conn)
conn.close()

print(f"Loaded {len(df):,} patient-year rows, {df['patient_id'].nunique()} patients")

# Restrict to recent-enough years where cost patterns are more comparable
# (Synthea simulates lifetimes back to the 1930s; healthcare economics that
# far back aren't meaningful for a "current risk" model)
df = df[df['year'] >= 2000].copy()
print(f"After restricting to year >= 2000: {len(df):,} rows")

# Label: top 20% of next_year_cost WITHIN each calendar year cohort
# (controls for cost inflation drift across decades)
df['high_cost_next_year'] = (
    df.groupby('year')['next_year_cost']
    .transform(lambda x: x >= x.quantile(0.80))
    .astype(int)
)

print(f"\nLabel balance:\n{df['high_cost_next_year'].value_counts(normalize=True)}")

# Encode categoricals
df['gender_M'] = (df['GENDER'] == 'M').astype(int)
race_dummies = pd.get_dummies(df['RACE'], prefix='race')
df = pd.concat([df, race_dummies], axis=1)

feature_cols = [
    'age_in_year', 'total_encounters', 'inpatient_encounters', 'emergency_encounters',
    'ambulatory_encounters', 'total_claim_cost', 'total_payer_coverage',
    'total_patient_responsibility', 'active_condition_count', 'medication_count',
    'has_commercial_payer', 'prior_year_cost', 'prior_year_inpatient',
    'prior_year_emergency', 'prior_year_conditions', 'INCOME', 'gender_M'
] + list(race_dummies.columns)

X = df[feature_cols].fillna(0)
y = df['high_cost_next_year']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTrain: {len(X_train)}, Test: {len(X_test)}")

scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
print(f"\nscale_pos_weight (neg/pos ratio): {scale_pos_weight:.2f}")

model = xgb.XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    eval_metric='auc',
    random_state=42,
    early_stopping_rounds=20,
)

model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=False
)

# 5-fold CV on training set
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(
    xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                       subsample=0.8, colsample_bytree=0.8,
                       scale_pos_weight=scale_pos_weight, random_state=42),
    X_train, y_train, cv=skf, scoring='roc_auc'
)
print(f"5-fold CV ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

y_pred_proba = model.predict_proba(X_test)[:, 1]
test_auc = roc_auc_score(y_test, y_pred_proba)
print(f"Test ROC-AUC: {test_auc:.4f}")

# Instead of the default 0.5 cutoff (wrong for an imbalanced target), pick the
# threshold that flags the top 20% highest-risk members -- matches the label
# definition and mirrors how a real risk-stratification program would operate
# (flag a fixed capacity of members for care management outreach).
threshold = np.quantile(y_pred_proba, 0.80)
y_pred = (y_pred_proba >= threshold).astype(int)

print(f"\nOperating threshold (top 20% predicted risk): {threshold:.4f}")
print("\nClassification report at that threshold:")
print(classification_report(y_test, y_pred, zero_division=0))

precisions, recalls, thresholds = precision_recall_curve(y_test, y_pred_proba)
pr_auc = np.trapezoid(precisions, recalls)
print(f"Precision-Recall AUC: {abs(pr_auc):.4f}")

# Save model and data for downstream use (SHAP, FastAPI, dashboard)
joblib.dump(model, "model.joblib")
X_test.to_csv("X_test.csv", index=False)
y_test.to_csv("y_test.csv", index=False)
X_train.to_csv("X_train.csv", index=False)
df.to_csv("full_panel_with_labels.csv", index=False)

print("\nSaved: model.joblib, X_test.csv, y_test.csv, X_train.csv, full_panel_with_labels.csv")
