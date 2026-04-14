# M5A-Stretch-Regularization-Explorer
# Regularization Explorer

This project shows how logistic regression changes when we adjust regularization strength.

Instead of using one model, we trained the model 20 times using different values of C (from 0.001 to 100). Then we tracked how each feature’s coefficient changes and plotted the results.

---

## What this project does

- Trains Logistic Regression with:
  - L1 regularization
  - L2 regularization
- Uses 20 different values of C (log scale)
- Records coefficients at each step
- Creates a plot showing how coefficients change over time

---

## Files

- `regularization_explorer.py` → main script
- `regularization_path.png` → the plot
- `l1_coefficients.csv` → coefficients for L1
- `l2_coefficients.csv` → coefficients for L2
- `data/telecom_churn.csv` → dataset

---

## How to run

```bash
python regularization_explorer.py