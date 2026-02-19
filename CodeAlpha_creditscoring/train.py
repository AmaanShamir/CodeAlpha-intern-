# =========================
# Phase 2: Improved Preprocessing + Evaluation
# =========================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)

from utils import save_model


# =========================
# 1. Load Dataset
# =========================

df = pd.read_csv(
    "data/german_credit.csv",
    sep=" ",
    header=None,
    names=[
        "status", "duration", "credit_history", "purpose", "amount",
        "savings", "employment", "installment_rate", "personal_status",
        "other_debtors", "residence_since", "property", "age",
        "other_installment_plans", "housing", "existing_credits",
        "job", "dependents", "telephone", "foreign_worker", "target"
    ]
)

# Target: 1 = good credit, 2 = bad credit â†’ binary
df["target"] = df["target"].map({1: 1, 2: 0})


# =========================
# 2. Split Features & Target
# =========================

X = df.drop("target", axis=1)
y = df["target"]


# =========================
# 3. Identify Column Types
# =========================

categorical_features = X.select_dtypes(include="object").columns.tolist()
numerical_features = X.select_dtypes(exclude="object").columns.tolist()


# =========================
# 4. Preprocessing Pipelines
# =========================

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


# =========================
# 5. Full ML Pipeline
# =========================

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        solver="lbfgs"
    ))
])


# =========================
# 6. Train-Test Split
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# =========================
# 7. Train Model
# =========================

print("ðŸš€ Training Logistic Regression with OneHotEncoder...")
model.fit(X_train, y_train)


# =========================
# 8. Evaluate Model
# =========================

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

print("\nðŸ“Š Evaluation Metrics")
print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-score  : {f1:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# =========================
# 9. Save Model
# =========================

save_model(model, "models/credit_model.pkl")
print("\nðŸ’¾ Model saved to models/credit_model.pkl")

