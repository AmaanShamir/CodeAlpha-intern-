# preprocess.py
"""
Data loading and preprocessing for Credit Scoring Model.

- Loads German Credit dataset
- Encodes categorical features
- Scales numerical features
- Splits data into train/test sets

This file is intentionally simple and script-based
to match CodeAlpha internship expectations.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


def load_and_preprocess_data(csv_path):
    """
    Load and preprocess the German Credit dataset.

    Parameters
    ----------
    csv_path : str
        Path to german_credit.csv

    Returns
    -------
    X_train, X_test, y_train, y_test
    """

    # Column names as per UCI German Credit dataset
    columns = [
        "status", "duration", "credit_history", "purpose", "amount",
        "savings", "employment", "installment_rate", "personal_status",
        "other_debtors", "residence_since", "property", "age",
        "other_installment_plans", "housing", "existing_credits",
        "job", "dependents", "telephone", "foreign_worker", "target"
    ]

    # Load dataset (space-separated, no header)
    df = pd.read_csv(csv_path, sep=" ", header=None, names=columns)

    # Target conversion:
    # 1 = Good credit â†’ 1
    # 2 = Bad credit  â†’ 0
    df["target"] = df["target"].map({1: 1, 2: 0})

    # Separate features and target
    X = df.drop("target", axis=1)
    y = df["target"]

    # Encode categorical columns
    categorical_cols = X.select_dtypes(include="object").columns
    label_encoders = {}

    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        label_encoders[col] = le

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test

