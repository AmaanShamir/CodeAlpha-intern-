"""
predict.py

Objective:
Use the trained credit scoring model to predict
whether a customer has Good or Bad credit.
"""

import numpy as np
from utils import load_model


def predict_credit():
    print("ðŸ“ Loading trained model...")
    model = load_model()

    # ---------------------------------
    # Sample input (example customer)
    # ---------------------------------
    # Features must match preprocess.py order:
    # [income, debts, payment_history, credit_utilization]
    sample_data = np.array([[50000, 12000, 0.85, 0.30]])

    print("ðŸ” Making prediction...")
    prediction = model.predict(sample_data)[0]
    probability = model.predict_proba(sample_data)[0][1]

    result = "Good Credit" if prediction == 1 else "Bad Credit"

    print("\nâœ… Credit Scoring Result")
    print("------------------------")
    print(f"Prediction : {result}")
    print(f"Confidence : {probability:.2f}")


if __name__ == "__main__":
    predict_credit()

