# Credit Scoring using Machine Learning

## ðŸ“Œ Project Overview

This project implements a **credit scoring system** using the **German Credit Dataset**. The goal is to predict whether a loan applicant is **creditworthy (Good Credit)** or **high risk (Bad Credit)** using machine learning models.

The project is structured in **phases**, gradually moving from a baseline model to advanced model comparison and tuning.

---

## ðŸ  Problem Statement

Banks and financial institutions must assess the risk associated with lending money. Incorrect decisions can lead to:

* **False approvals** â†’ financial loss
* **False rejections** â†’ loss of potential customers

This project builds and evaluates models that help make **data-driven credit decisions**.

---

## ðŸ“Š Dataset

* **Name:** German Credit Dataset
* **Samples:** 1000
* **Features:** 20 (categorical + numerical)
* **Target:** Credit Risk

  * `1` â†’ Good Credit
  * `0` â†’ Bad Credit

The dataset is whitespace-separated and requires special handling while loading.

---

## ðŸ› ï¸ Technologies Used

* Python 3.13
* Pandas, NumPy
* Scikit-learn
* XGBoost
* Matplotlib

---

## ðŸ“ Project Structure

```
credit_scoring/
â”‚
â”œâ”€â”€ data/
â”‚   â””â”€â”€ german_credit.csv
â”‚
â”œâ”€â”€ phase2_baseline.py
â”œâ”€â”€ phase3_credit_models.py
â”œâ”€â”€ README.md
â””â”€â”€ requirements.txt
```

---

## âšï¸ Phase 2: Baseline Model

### âœ” Implemented

* Logistic Regression
* OneHotEncoder + StandardScaler
* Pipeline & ColumnTransformer
* Evaluation Metrics:

  * Accuracy
  * Precision
  * Recall
  * F1-score
  * ROC-AUC

### ðŸŽ¯ Goal

Establish a **simple, interpretable baseline** before moving to advanced models.

---

## ðŸš€ Phase 3: Advanced Models & Evaluation

### âœ” Models Trained

1. Logistic Regression
2. Random Forest Classifier
3. XGBoost Classifier

---

### ðŸ“ˆ Evaluation Metrics (Credit Scoring Context)

* **Accuracy:** Overall correctness
* **Precision:** How many approved loans were actually safe
* **Recall:** How many risky customers were correctly identified
* **F1-score:** Balance between precision & recall
* **ROC-AUC:** Ability to separate good vs bad borrowers

---

### ðŸ“Š Visualizations

* ROC Curve comparison for all models
* Feature importance plots (Random Forest & XGBoost)

---

### ðŸ” Hyperparameter Tuning

* GridSearchCV used for:

  * Random Forest
  * XGBoost

Purpose:

* Improve generalization
* Reduce overfitting
* Optimize decision boundaries

---

## â–ï¸ How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Phase 3

```bash
cd credit_scoring
python phase3_credit_models.py
```

---

## ðŸ“Œ Key Learnings

* Proper preprocessing is critical for mixed-type datasets
* ROC-AUC is more reliable than accuracy in imbalanced problems
* Tree-based models capture non-linear risk patterns better
* Feature importance improves **model interpretability**

---



---

## ðŸ“¬ Author

**Amaan Shamir Shaikh**
Computer Engineering Student | ML & Software Development Enthusiast

---

âœ… Project ready for academic submission & interviews

