import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import CCA
from sklearn.impute import SimpleImputer
from scipy.stats import pearsonr

data = pd.read_csv("D:/Semester 6/Multivariate/project/dirty_v3_path.csv")

# Remove unwanted columns
data = data.drop(columns=[col for col in data.columns if "Unnamed" in col], errors="ignore")


categorical_cols = data.select_dtypes(include=["object"]).columns

data_encoded = pd.get_dummies(
    data,
    columns=categorical_cols,
    drop_first=True
)

imputer = SimpleImputer(strategy="mean")
data_imputed = pd.DataFrame(
    imputer.fit_transform(data_encoded),
    columns=data_encoded.columns
)

lifestyle_keywords = [
    "sleep", "stress", "exercise", "activity",
    "smoking", "alcohol", "diet", "water",
    "steps", "screen"
]

medical_keywords = [
    "bmi", "glucose", "blood", "pressure",
    "cholesterol", "heart", "diabetes",
    "insulin", "age", "weight"
]

X_cols = [
    col for col in data_imputed.columns
    if any(key in col.lower() for key in lifestyle_keywords)
]

Y_cols = [
    col for col in data_imputed.columns
    if any(key in col.lower() for key in medical_keywords)
]

if len(X_cols) == 0 or len(Y_cols) == 0:
    raise ValueError("❌ Columns not detected automatically. Please select manually.")

X = data_imputed[X_cols]
Y = data_imputed[Y_cols]

scaler_X = StandardScaler()
scaler_Y = StandardScaler()

X_scaled = scaler_X.fit_transform(X)
Y_scaled = scaler_Y.fit_transform(Y)

n_components = min(X_scaled.shape[1], Y_scaled.shape[1])

cca = CCA(n_components=n_components)
X_c, Y_c = cca.fit_transform(X_scaled, Y_scaled)

canonical_corrs = []

for i in range(n_components):
    corr, p_value = pearsonr(X_c[:, i], Y_c[:, i])
    canonical_corrs.append((i + 1, corr, p_value))

cca_results = pd.DataFrame(
    canonical_corrs,
    columns=["Component", "Correlation", "p-value"]
)

print("\n=== Canonical Correlations ===")
print(cca_results)

plt.figure(figsize=(8, 5))
sns.barplot(x="Component", y="Correlation", data=cca_results)
plt.title("Canonical Correlations")
plt.ylim(0, 1)
plt.show()

X_loadings = pd.DataFrame(
    np.corrcoef(X_scaled.T, X_c.T)[:X_scaled.shape[1], X_scaled.shape[1]:],
    index=X_cols,
    columns=[f"X_CV{i+1}" for i in range(n_components)]
)

Y_loadings = pd.DataFrame(
    np.corrcoef(Y_scaled.T, Y_c.T)[:Y_scaled.shape[1], Y_scaled.shape[1]:],
    index=Y_cols,
    columns=[f"Y_CV{i+1}" for i in range(n_components)]
)

plt.figure(figsize=(10, 6))
sns.heatmap(X_loadings, cmap="coolwarm", center=0)
plt.title("X Loadings")
plt.show()

plt.figure(figsize=(10, 6))
sns.heatmap(Y_loadings, cmap="coolwarm", center=0)
plt.title("Y Loadings")
plt.show()

plt.figure(figsize=(6, 5))
plt.scatter(X_c[:, 0], Y_c[:, 0])
plt.xlabel("X Canonical 1")
plt.ylabel("Y Canonical 1")
plt.title("First Canonical Variables")
plt.show()

def permutation_test(X_scaled, Y_scaled, n_perm=200):
    cca_temp = CCA(n_components=1)
    X_real, Y_real = cca_temp.fit_transform(X_scaled, Y_scaled)
    real_corr = pearsonr(X_real[:, 0], Y_real[:, 0])[0]

    perm_corrs = []

    for _ in range(n_perm):
        Y_perm = np.random.permutation(Y_scaled)
        X_p, Y_p = cca_temp.fit_transform(X_scaled, Y_perm)
        perm_corrs.append(pearsonr(X_p[:, 0], Y_p[:, 0])[0])

    p_val = np.mean(np.array(perm_corrs) >= real_corr)
    return real_corr, p_val, perm_corrs

real_corr, p_val, perm_corrs = permutation_test(X_scaled, Y_scaled)

print("\nPermutation Test:")
print("Correlation:", real_corr)
print("p-value:", p_val)

plt.figure(figsize=(8, 5))
sns.histplot(perm_corrs, bins=30)
plt.axvline(real_corr, color='red')
plt.title("Permutation Test")
plt.show()

print("\n=== Interpretation ===")

if real_corr > 0.7:
    print("Strong relationship between lifestyle and medical features.")
elif real_corr > 0.4:
    print("Moderate relationship between lifestyle and medical features.")
else:
    print("Weak relationship.")

print("\nTop X features:")
print(X_loadings["X_CV1"].abs().sort_values(ascending=False).head())

print("\nTop Y features:")
print(Y_loadings["Y_CV1"].abs().sort_values(ascending=False).head())

print("""
CCA is useful in Data Science and AI for:
- Feature extraction
- Multi-view learning
- Dimensionality reduction
- Healthcare analytics
""")

cca_results.to_csv("cca_results.csv", index=False)
X_loadings.to_csv("x_loadings.csv")
Y_loadings.to_csv("y_loadings.csv")

print("\nSaved successfully.")