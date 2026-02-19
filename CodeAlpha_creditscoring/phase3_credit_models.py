# =====================================================
# PHASE 3: Credit Scoring â€“ Model Comparison & Tuning
# =====================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve
)

from xgboost import XGBClassifier


# -------------------------
# 1. Load Dataset (FIXED)
# -------------------------
print("ðŸš€ Phase 3 script started")

columns = [
    "status", "duration", "credit_history", "purpose", "amount",
    "savings", "employment", "installment_rate", "personal_status",
    "other_debtors", "residence_since", "property", "age",
    "other_installment_plans", "housing", "existing_credits",
    "job", "dependents", "telephone", "foreign_worker", "target"
]

df = pd.read_csv(
    "data/german_credit.csv",
    sep=r"\s+",          # âœ… FIX
    header=None,
    names=columns,
    engine="python"      # âœ… FIX
)

print("âœ… Dataset loaded successfully")
print("Shape:", df.shape)
print(df.head())


# -------------------------
# 2. Target conversion
# -------------------------
# 1 = Good credit, 2 = Bad credit
df["target"] = df["target"].map({1: 1, 2: 0})


# -------------------------
# 3. Split features & target
# -------------------------
X = df.drop("target", axis=1)
y = df["target"]


# -------------------------
# 4. Column identification
# -------------------------
categorical_features = X.select_dtypes(include="object").columns.tolist()
numerical_features = X.select_dtypes(exclude="object").columns.tolist()


# -------------------------
# 5. Preprocessing
# -------------------------
numeric_transformer = StandardScaler()

categorical_transformer = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# -------------------------
# 6. Train-test split
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# -------------------------
# 7. Models
# -------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ),
    "XGBoost": XGBClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=5,
        eval_metric="logloss",
        random_state=42
    )
}


# -------------------------
# 8. Training & Evaluation
# -------------------------
results = {}
roc_curves = {}

for name, model in models.items():
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    results[name] = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_prob)
    }

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_curves[name] = (fpr, tpr)


# -------------------------
# 9. Results table
# -------------------------
results_df = pd.DataFrame(results).T
print("\nðŸ“Š MODEL COMPARISON")
print(results_df.round(4))


# -------------------------
# 10. ROC Curve
# -------------------------
plt.figure(figsize=(8, 6))

for name, (fpr, tpr) in roc_curves.items():
    plt.plot(fpr, tpr, label=name)

plt.plot([0, 1], [0, 1], "--", color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.grid(True)
plt.show()


print("\nâœ… Phase 3 completed successfully")

