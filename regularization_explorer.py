import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression


# =========================
# 1) Load data
# =========================
df = pd.read_csv("data/telecom_churn.csv")
target_col = "churned"
if df[target_col].dtype == "object":
    y = df[target_col].map({"Yes": 1, "No": 0})
else:
    y = df[target_col]

X = df.drop(columns=[target_col])

# بعض نسخ الداتا يكون هذا العمود نصّي
if "TotalCharges" in X.columns:
    X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")


# =========================
# 2) Preprocessing
# =========================
numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
categorical_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_cols),
    ("cat", categorical_transformer, categorical_cols)
])

X_processed = preprocessor.fit_transform(X)
feature_names = preprocessor.get_feature_names_out()


# =========================
# 3) Train models for 20 C values
# =========================
C_values = np.logspace(-3, 2, 20)

l1_coefs = []
l2_coefs = []

for C in C_values:
    l1_model = LogisticRegression(
        penalty="l1",
        C=C,
        solver="saga",
        max_iter=5000,
        random_state=42
    )
    l1_model.fit(X_processed, y)
    l1_coefs.append(l1_model.coef_[0])

    l2_model = LogisticRegression(
        penalty="l2",
        C=C,
        solver="lbfgs",
        max_iter=5000,
        random_state=42
    )
    l2_model.fit(X_processed, y)
    l2_coefs.append(l2_model.coef_[0])

l1_coefs = np.array(l1_coefs)
l2_coefs = np.array(l2_coefs)


# =========================
# 4) Find features zeroed out first under L1
# =========================
zero_threshold = 1e-6
first_zero_info = []

for j, feat in enumerate(feature_names):
    zero_indices = np.where(np.abs(l1_coefs[:, j]) <= zero_threshold)[0]
    if len(zero_indices) > 0:
        first_zero_c = C_values[zero_indices[0]]
        first_zero_info.append((feat, first_zero_c))

first_zero_info_sorted = sorted(first_zero_info, key=lambda x: x[1], reverse=True)


# =========================
# 5) Plot
# =========================
fig, axes = plt.subplots(1, 2, figsize=(18, 7), sharey=True)

for j, feat in enumerate(feature_names):
    axes[0].plot(C_values, l1_coefs[:, j], linewidth=1)

axes[0].set_xscale("log")
axes[0].set_title("L1 Regularization Path")
axes[0].set_xlabel("C (log scale)")
axes[0].set_ylabel("Coefficient value")
axes[0].axhline(0, linestyle="--", linewidth=1)

for j, feat in enumerate(feature_names):
    axes[1].plot(C_values, l2_coefs[:, j], linewidth=1)

axes[1].set_xscale("log")
axes[1].set_title("L2 Regularization Path")
axes[1].set_xlabel("C (log scale)")
axes[1].axhline(0, linestyle="--", linewidth=1)

top_to_annotate = 8
for feat, c_zero in first_zero_info_sorted[:top_to_annotate]:
    j = list(feature_names).index(feat)
    idx = np.argmin(np.abs(C_values - c_zero))
    y_val = l1_coefs[idx, j]
    axes[0].annotate(
        feat,
        xy=(C_values[idx], y_val),
        xytext=(5, 5),
        textcoords="offset points",
        fontsize=8
    )

plt.tight_layout()
plt.savefig("regularization_path.png", dpi=300, bbox_inches="tight")
plt.show()


# =========================
# 6) Save coefficient tables
# =========================
l1_df = pd.DataFrame(l1_coefs, columns=feature_names)
l1_df.insert(0, "C", C_values)
l1_df.to_csv("l1_coefficients.csv", index=False)

l2_df = pd.DataFrame(l2_coefs, columns=feature_names)
l2_df.insert(0, "C", C_values)
l2_df.to_csv("l2_coefficients.csv", index=False)

print("Saved files:")
print("- regularization_path.png")
print("- l1_coefficients.csv")
print("- l2_coefficients.csv")

print("\nTop features zeroed out first under L1:")
for feat, c_zero in first_zero_info_sorted[:10]:
    print(f"{feat}: first reaches ~0 at C={c_zero:.4f}")