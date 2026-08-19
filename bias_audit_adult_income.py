import pandas as pd
import numpy as np

# UCI Adult Income dataset — direct URL se load hoga
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"

columns = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"
]

df = pd.read_csv(url, names=columns, na_values=" ?", skipinitialspace=True)

print("Shape:", df.shape)
print(df.head())
print("\nMissing values:\n", df.isnull().sum())
print("\nSensitive attribute 'sex' distribution:\n", df['sex'].value_counts())
print("\nSensitive attribute 'race' distribution:\n", df['race'].value_counts())
print("\nTarget 'income' distribution:\n", df['income'].value_counts())

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Clean rows with missing values
df = df.dropna()

# Encode target: <=50K -> 0, >50K -> 1
df['income'] = df['income'].apply(lambda x: 1 if x == '>50K' else 0)

# Keep a copy of sensitive attributes BEFORE encoding (for subgroup analysis later)
sensitive_sex = df['sex'].copy()
sensitive_race = df['race'].copy()

# Encode categorical columns
cat_cols = df.select_dtypes(include='object').columns
le = LabelEncoder()
for col in cat_cols:
    df[col] = le.fit_transform(df[col])


# Print encoding mappings for reference (used when testing the API)
print("\n=== Encoding Mappings (for API testing) ===")
df_original = pd.read_csv(url, names=columns, na_values=" ?", skipinitialspace=True).dropna()
for col in ['workclass', 'education', 'marital-status', 'occupation', 'native-country']:
    le_temp = LabelEncoder()
    le_temp.fit(df_original[col])
    mapping = dict(zip(le_temp.classes_, le_temp.transform(le_temp.classes_)))
    print(f"\n{col}:")
    print(mapping)
    
# Features and target
X = df.drop('income', axis=1)
y = df['income']

# Train-test split (keep sensitive attributes aligned using index)
X_train, X_test, y_train, y_test, sex_train, sex_test, race_train, race_test = train_test_split(
    X, y, sensitive_sex, sensitive_race, test_size=0.2, random_state=42, stratify=y
)

# Train baseline Logistic Regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Overall metrics
print("\n=== Overall Baseline Metrics ===")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))

def subgroup_metrics(y_true, y_pred, group_labels, group_name):
    print(f"\n=== Subgroup Metrics by {group_name} ===")
    results = {}
    for group in group_labels.unique():
        mask = (group_labels == group)
        if mask.sum() == 0:
            continue
        acc = accuracy_score(y_true[mask], y_pred[mask])
        prec = precision_score(y_true[mask], y_pred[mask], zero_division=0)
        rec = recall_score(y_true[mask], y_pred[mask], zero_division=0)
        f1 = f1_score(y_true[mask], y_pred[mask], zero_division=0)
        results[group] = {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "n": mask.sum()}
        print(f"\n{group} (n={mask.sum()}):")
        print(f"  Accuracy:  {acc:.4f}")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall:    {rec:.4f}")
        print(f"  F1 Score:  {f1:.4f}")
    return results

# Reset index so masks align correctly
y_test_reset = y_test.reset_index(drop=True)
y_pred_series = pd.Series(y_pred).reset_index(drop=True)
sex_test_reset = sex_test.reset_index(drop=True)
race_test_reset = race_test.reset_index(drop=True)

sex_results = subgroup_metrics(y_test_reset, y_pred_series, sex_test_reset, "Sex")
race_results = subgroup_metrics(y_test_reset, y_pred_series, race_test_reset, "Race")

# ============ FAIRNESS METRICS ============
print("\n=== Fairness Metrics (Sex: Male vs Female) ===")

# Selection rate = % of group predicted as >50K (positive prediction rate)
male_mask = (sex_test_reset == 'Male')
female_mask = (sex_test_reset == 'Female')

male_selection_rate = y_pred_series[male_mask].mean()
female_selection_rate = y_pred_series[female_mask].mean()

print(f"Male selection rate (predicted >50K):   {male_selection_rate:.4f}")
print(f"Female selection rate (predicted >50K): {female_selection_rate:.4f}")

# 1. Demographic Parity Difference
dpd = male_selection_rate - female_selection_rate
print(f"\nDemographic Parity Difference (Male - Female): {dpd:.4f}")

# 2. Disparate Impact Ratio (should be >= 0.8 to pass the "80% rule")
dir_ratio = female_selection_rate / male_selection_rate
print(f"Disparate Impact Ratio (Female/Male): {dir_ratio:.4f}")
if dir_ratio < 0.8:
    print("⚠️  FAILS the 80% rule — indicates adverse impact against Female group")

# 3. Equalized Odds Difference (difference in TPR i.e. Recall, and FPR between groups)
male_recall = recall_score(y_test_reset[male_mask], y_pred_series[male_mask])
female_recall = recall_score(y_test_reset[female_mask], y_pred_series[female_mask])
eod_tpr = male_recall - female_recall
print(f"\nEqualized Odds Difference (TPR gap, Male - Female): {eod_tpr:.4f}")

# ============ DIAGNOSIS: WHY IS THIS HAPPENING? ============
print("\n=== Diagnosis: Root Cause Analysis ===")

# 1. Check actual label rate by sex in the FULL training data (before prediction)
train_sex_income = pd.DataFrame({'sex': sex_train.reset_index(drop=True), 'income': y_train.reset_index(drop=True)})
print("\nActual (true) >50K rate by Sex in TRAINING data:")
print(train_sex_income.groupby('sex')['income'].mean())

# 2. Check hours-per-week by sex (common proxy feature)
print("\nAverage hours-per-week by Sex:")
hours_by_sex = pd.DataFrame({'sex': sensitive_sex.reset_index(drop=True), 'hours': df['hours-per-week'].reset_index(drop=True)})
print(hours_by_sex.groupby('sex')['hours'].mean())

# 3. Check marital-status / relationship correlation with sex (common proxy in Adult dataset)
print("\nRelationship category counts by Sex:")
relationship_by_sex = pd.DataFrame({'sex': sensitive_sex.reset_index(drop=True), 'relationship': df['relationship'].reset_index(drop=True)})
print(pd.crosstab(relationship_by_sex['sex'], relationship_by_sex['relationship']))

# ============ MITIGATION: Remove proxy feature 'relationship' ============
print("\n=== Mitigation: Removing 'relationship' proxy feature ===")

X_train_mitigated = X_train.drop('relationship', axis=1)
X_test_mitigated = X_test.drop('relationship', axis=1)

model_mitigated = LogisticRegression(max_iter=2000)
model_mitigated.fit(X_train_mitigated, y_train)
y_pred_mitigated = model_mitigated.predict(X_test_mitigated)
y_pred_mitigated_series = pd.Series(y_pred_mitigated).reset_index(drop=True)

# Overall metrics after mitigation
print("\n--- Overall Metrics AFTER Mitigation ---")
acc_after = accuracy_score(y_test, y_pred_mitigated)
prec_after = precision_score(y_test, y_pred_mitigated)
rec_after = recall_score(y_test, y_pred_mitigated)
f1_after = f1_score(y_test, y_pred_mitigated)
print(f"Accuracy:  {acc_after:.4f}")
print(f"Precision: {prec_after:.4f}")
print(f"Recall:    {rec_after:.4f}")
print(f"F1 Score:  {f1_after:.4f}")

# Fairness metrics after mitigation
male_sel_after = y_pred_mitigated_series[male_mask].mean()
female_sel_after = y_pred_mitigated_series[female_mask].mean()
dpd_after = male_sel_after - female_sel_after
dir_after = female_sel_after / male_sel_after

male_recall_after = recall_score(y_test_reset[male_mask], y_pred_mitigated_series[male_mask])
female_recall_after = recall_score(y_test_reset[female_mask], y_pred_mitigated_series[female_mask])
eod_after = male_recall_after - female_recall_after

print(f"\nMale selection rate:   {male_sel_after:.4f}")
print(f"Female selection rate: {female_sel_after:.4f}")
print(f"Demographic Parity Difference: {dpd_after:.4f}  (was {dpd:.4f})")
print(f"Disparate Impact Ratio: {dir_after:.4f}  (was {dir_ratio:.4f})")
print(f"Equalized Odds Difference (Recall gap): {eod_after:.4f}  (was {eod_tpr:.4f})")

print(f"\n--- COST vs BENEFIT ---")
print(f"Accuracy change: {acc_after - accuracy_score(y_test, y_pred):.4f}")
print(f"Fairness (Disparate Impact) improvement: {dir_after - dir_ratio:.4f}")

import pickle
import json

# Save the mitigated model
with open('model_mitigated.pkl', 'wb') as f:
    pickle.dump(model_mitigated, f)

# Save the fairness report as JSON (API will serve this)
fairness_report = {
    "model_version": "v1.0-mitigated",
    "features_used": list(X_train_mitigated.columns),
    "overall_metrics": {
        "accuracy": acc_after,
        "precision": prec_after,
        "recall": rec_after,
        "f1_score": f1_after
    },
    "subgroup_metrics_by_sex": {
        "male": {"selection_rate": male_sel_after, "recall": male_recall_after},
        "female": {"selection_rate": female_sel_after, "recall": female_recall_after}
    },
    "fairness_metrics": {
        "demographic_parity_difference": dpd_after,
        "disparate_impact_ratio": dir_after,
        "equalized_odds_difference": eod_after
    },
    "known_limitation": "Model underperforms for Female subgroup (Disparate Impact Ratio 0.46, below 0.8 fairness threshold). Diagnosed root causes: label bias in training data (Female true >50K rate 10.8% vs Male 30.6%) and the 'relationship' feature acting as a gender proxy (now removed as mitigation).",
    "mitigation_applied": "Removed 'relationship' proxy feature",
    "accuracy_cost": acc_after - accuracy_score(y_test, y_pred)
}

with open('fairness_report.json', 'w') as f:
    json.dump(fairness_report, f, indent=2)

print("\n✅ Model saved as model_mitigated.pkl")
print("✅ Fairness report saved as fairness_report.json")
print("\nFeature order expected by model:")
print(list(X_train_mitigated.columns))
