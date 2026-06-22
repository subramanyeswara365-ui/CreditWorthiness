# CreditWorthiness

Predict an individual's creditworthiness using past financial data.

## Dataset

`Credit Score Classification Dataset.csv` includes:

- Age, Gender, Income, Education, Marital Status
- Number of Children, Home Ownership
- Credit Score (target: Low / Average / High)

## Approach

- Feature engineering from financial history
- Classification with Logistic Regression, Decision Tree, and Random Forest
- Evaluation using Precision, Recall, F1-Score, and ROC-AUC

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python creditworthiness_prediction.py
```

Results and plots are saved to the `outputs/` directory.
