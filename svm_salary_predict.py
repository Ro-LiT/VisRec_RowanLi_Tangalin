"""
SVM Salary Predictor — Predicts `experience_level` from the 2024 Salary Dataset.

Pipeline:
  1. Load, deduplicate, drop redundant columns, resolve conflicting labels.
  2. Engineer features (binarize employment_type, group rare job titles, cast remote_ratio).
  3. ColumnTransformer (RobustScaler + OneHotEncoder + passthrough).
  4. RandomizedSearchCV over SVC hyperparameters.
  5. Evaluate on a stratified hold-out set.
"""

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV, validation_curve
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
)
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------------------------
# 1. Data Loading & Cleaning
# ---------------------------------------------------------------------------
df = pd.read_csv("Dataset salary 2024.csv")

# Drop exact duplicate rows
df = df.drop_duplicates()

# Drop redundant columns — keep only salary_in_usd for income and company_location for geography
df = df.drop(columns=["salary", "salary_currency", "employee_residence"])

# Separate target from features
target = "experience_level"
feature_cols = [col for col in df.columns if col != target]

# ---------------------------------------------------------------------------
# Resolve conflicting label profiles via majority-vote FILTERING.
#
# Three kinds of row repetition (after exact-duplicate removal):
#   1. Exact duplicates — same features AND same label.
#      Already removed by drop_duplicates() above. They carry zero new
#      information and merely inflate sample counts.
#
#   2. Repeated non-conflicting profiles — same features, same label, but
#      differ in at least one dropped column (e.g. salary_currency before
#      it was removed). These are genuinely distinct observations that
#      happen to map to identical feature vectors. They carry valid
#      frequency / density information and MUST be preserved.
#
#   3. Conflicting profiles — same features, DIFFERENT labels.
#      These are the only rows that need resolution. The majority label
#      is the best point-estimate; only minority-label rows are removed.
#      Majority-label rows are kept at their natural frequency.
#
# Why preserving multiplicity matters:
#   Collapsing repeated profiles to a single row (groupby+agg) erases
#   empirical density. If 200 Data Scientists in the US all have "SE"
#   experience, that is strong signal. Reducing them to one row treats
#   that profile as equally prevalent as one seen only once — the
#   classifier loses the ability to learn that some (feature → label)
#   mappings are far more common than others. SVC soft-margin behavior
#   is directly influenced by per-sample penalty (C scales loss), so
#   collapsing distorts the decision boundary by equalising weights
#   across rare and common profiles.
#
# Edge cases:
#   - Ties: value_counts() is stable (first appearance breaks ties), so
#     index[0] is deterministic.
#   - No conflicts: the dataset passes through unchanged.
# ---------------------------------------------------------------------------

# Identify rows belonging to feature profiles with >1 unique label
conflict_mask = df.groupby(feature_cols, dropna=False)[target].transform(
    lambda s: s.nunique() > 1
)

n_conflict_rows = conflict_mask.sum()
n_conflict_groups = df.loc[conflict_mask, feature_cols].drop_duplicates().shape[0]
print(f"Conflicting profiles: {n_conflict_groups} unique feature groups "
      f"({n_conflict_rows} rows, {n_conflict_rows / len(df):.2%} of dataset)")

if n_conflict_rows > 0:
    # Majority label for each feature-profile group
    majority_label = df.groupby(feature_cols, dropna=False)[target].transform(
        lambda s: s.value_counts().index[0]
    )
    # Keep rows that are EITHER non-conflicting OR match the majority label
    keep_mask = ~conflict_mask | (df[target] == majority_label)

    n_removed = (~keep_mask).sum()
    df = df[keep_mask]
    print(f"Removed {n_removed} minority-conflict rows "
          f"({n_removed / n_conflict_rows:.2%} of conflicting rows)")
else:
    print("No conflicting profiles found — dataset unchanged.")

# Rebuild X and y after cleaning
y = df[target]
X = df.drop(columns=[target])

print(f"Dataset shape after cleaning: {X.shape}")
print(f"Target distribution:\n{y.value_counts()}\n")

# ---------------------------------------------------------------------------
# 2. Feature Engineering (applied BEFORE the scikit‑learn Pipeline)
# ---------------------------------------------------------------------------

# 2a. Binarize employment_type: 1 if full-time, 0 otherwise
# We do this for efficiency as full-time is the overwhelming majority
X["is_full_time"] = (X["employment_type"] == "FT").astype(int)
X = X.drop(columns=["employment_type"])

# 2b. Group rare job titles (appearing < 5 times) into "Other"
title_counts = X["job_title"].value_counts()
rare_titles = title_counts[title_counts < 5].index
X["job_title"] = X["job_title"].replace(rare_titles, "Other")
print(f"Job titles after grouping rare (<5): {X['job_title'].nunique()} unique values.\n")

# 2c. Cast remote_ratio to string so it's treated as categorical (0→On-site, 50→Hybrid, 100→Remote)
X["remote_ratio"] = X["remote_ratio"].astype(str)

# ---------------------------------------------------------------------------
# 3. Preprocessing Pipeline
# ---------------------------------------------------------------------------
numerical_features = ["salary_in_usd"]
categorical_features = ["job_title", "company_location", "company_size", "remote_ratio"]
passthrough_features = ["work_year", "is_full_time"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", RobustScaler(), numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("pass", "passthrough", passthrough_features),
    ]
)

# ---------------------------------------------------------------------------
# 4. Train/Test Split (stratified)
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}\n")

# ---------------------------------------------------------------------------
# 5. Modelling Pipeline & RandomizedSearchCV
# ---------------------------------------------------------------------------
pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("svc", SVC(class_weight="balanced", random_state=42)),
    ]
)

param_grid = {
    "svc__C": [0.1, 1, 10],
    "svc__gamma": ["scale", "auto", 0.1, 0.01],
    "svc__kernel": ["rbf"],
}

search = GridSearchCV(
    pipeline,
    param_grid=param_grid,
    cv=3,
    scoring="f1_weighted",
    n_jobs=-1,
    verbose=1,
)

print("Starting GridSearchCV ...")
search.fit(X_train, y_train)

# ---------------------------------------------------------------------------
# 6. Results
# ---------------------------------------------------------------------------
print(f"\nBest hyperparameters: {search.best_params_}")
print(f"Best CV score (weighted F1): {search.best_score_:.4f}")

# Predict on test set
y_pred = search.predict(X_test)

print("\n" + "=" * 60)
print("Classification Report (Test Set)")
print("=" * 60)
print(classification_report(y_test, y_pred))

# F1 scores — macro and weighted
macro_f1 = f1_score(y_test, y_pred, average="macro")
weighted_f1 = f1_score(y_test, y_pred, average="weighted")
print(f"Macro F1 Score:    {macro_f1:.4f}")
print(f"Weighted F1 Score: {weighted_f1:.4f}")

# Confusion matrix (raw counts)
cm = confusion_matrix(y_test, y_pred, labels=search.classes_)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=search.classes_,
            yticklabels=search.classes_)
plt.title("Confusion Matrix (Test Set)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("svm_salary_confusion_matrix.png")
plt.close()
print("Confusion matrix saved to svm_salary_confusion_matrix.png")

# Normalized confusion matrix (row-wise → recall per class)
cm_norm = cm / cm.sum(axis=1, keepdims=True)

plt.figure(figsize=(8, 6))
sns.heatmap(cm_norm, annot=True, fmt=".2%", cmap="Blues",
            xticklabels=search.classes_,
            yticklabels=search.classes_)
plt.title("Confusion Matrix (Normalized)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("svm_salary_confusion_matrix_norm.png")
plt.close()
print("Normalized confusion matrix saved to svm_salary_confusion_matrix_norm.png")

# ---------------------------------------------------------------------------
# 7. Validation Curve — C parameter analysis
# ---------------------------------------------------------------------------
# What C controls:
#   C is the L2 regularisation strength INVERSE. Small C → strong
#   regularisation (wider margin, more tolerance for misclassified points).
#   Large C → weak regularisation (narrower margin, harder fit to the
#   training data). In the SVM dual formulation, C acts as an upper bound
#   on the Lagrange multipliers αᵢ, capping each sample's influence on
#   the decision boundary.
#
# Why logarithmic spacing:
#   C's effect is multiplicative, not additive. Changing C from 0.001
#   → 0.1 has roughly the same qualitative impact as 0.1 → 10 or
#   10 → 1000. Linear spacing would oversample the high range (where
#   behaviour saturates) and undersample the low range (where the
#   underfitting → good-fit transition actually happens). Log spacing
#   yields uniform coverage in "order of magnitude" space.
#
# How to interpret the validation curve:
#   - Train ↑  Val ↓  (gap widening)    → overfitting  (C too large)
#   - Train ↓  Val ↓  (both low)        → underfitting (C too small)
#   - Train ≈ Val  &  Val plateaued     → good generalisation
#   - The best C is where the validation score peaks (or plateaus) with
#     the smallest train/val gap — i.e. maximum validation score.
# ---------------------------------------------------------------------------

C_range = np.logspace(-3, 3, 7)
gamma = search.best_params_.get("svc__gamma", "scale")

# Fix gamma at the best value so only C varies across the curve
pipeline.set_params(svc__gamma=gamma, svc__kernel="rbf")

train_scores, val_scores = validation_curve(
    pipeline,
    X_train, y_train,
    param_name="svc__C",
    param_range=C_range,
    cv=5,
    scoring="f1_weighted",
    n_jobs=-1,
    verbose=1,
)

train_mean = train_scores.mean(axis=1)
train_std  = train_scores.std(axis=1)
val_mean   = val_scores.mean(axis=1)
val_std    = val_scores.std(axis=1)

# Numeric summary table
print("\n" + "=" * 60)
print("Validation Curve — C parameter (gamma=%s)" % gamma)
print("=" * 60)
print(f"{'C':>10}  {'Train F1':>10}  {'Val F1':>10}  {'Std Dev':>10}  {'Gap':>10}")
print("-" * 60)
for i, C in enumerate(C_range):
    gap = train_mean[i] - val_mean[i]
    print(f"{C:>10.4f}  {train_mean[i]:>10.4f}  {val_mean[i]:>10.4f}  "
          f"{val_std[i]:>10.4f}  {gap:>10.4f}")

best_idx = np.argmax(val_mean)
print(f"\nBest C = {C_range[best_idx]:.4f}  "
      f"(val F1 = {val_mean[best_idx]:.4f}, gap = {train_mean[best_idx] - val_mean[best_idx]:.4f})")

# Validation-curve plot with std bands
fig, ax = plt.subplots(figsize=(8, 5))

ax.fill_between(C_range, train_mean - train_std, train_mean + train_std,
                alpha=0.12, color="steelblue")
ax.fill_between(C_range, val_mean - val_std, val_mean + val_std,
                alpha=0.12, color="darkorange")
ax.plot(C_range, train_mean, "o-", color="steelblue", linewidth=2,
        markersize=6, label="Train (weighted F1)")
ax.plot(C_range, val_mean, "s-", color="darkorange", linewidth=2,
        markersize=6, label="Validation (weighted F1)")
ax.axvline(C_range[best_idx], color="gray", linestyle="--", alpha=0.5,
           label=f"Best C={C_range[best_idx]:.4f}")

ax.set_xscale("log")
ax.set_xlabel("C (regularisation inverse)")
ax.set_ylabel("Weighted F1 Score")
ax.set_title(f"Validation Curve — SVC C parameter (gamma={gamma})")
ax.legend(loc="lower right")
bottom = max(0.0, min(val_mean.min(), train_mean.min()) - 0.08)
ax.set_ylim(bottom=bottom, top=1.0)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("svm_salary_validation_curve.png")
plt.close()
print("Validation curve saved to svm_salary_validation_curve.png")
