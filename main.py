import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from itertools import combinations
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import r2_score, mean_squared_error

# -----------------------------
# 0. CREATE OUTPUT FOLDER
# -----------------------------
output_dir = "qsar_results"
os.makedirs(output_dir, exist_ok=True)

# -----------------------------
# 1. LOAD DATA
# -----------------------------
df = pd.read_csv("final_cleaned_qsar.csv")
df.columns = df.columns.str.strip()

target = "pIC50"

if "SMILES" in df.columns:
    df = df.drop(columns=["SMILES"])

X = df.drop(columns=[target])
y = df[target]

# -----------------------------
# 2. REMOVE CORRELATED FEATURES
# -----------------------------
corr_matrix = X.corr().abs()
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
to_drop = [col for col in upper.columns if any(upper[col] > 0.85)]
X = X.drop(columns=to_drop)

print("After correlation filtering:", X.shape)

# -----------------------------
# 3. SELECT TOP FEATURES
# -----------------------------
corr_with_target = X.corrwith(y).abs().sort_values(ascending=False)
top15_features = corr_with_target.head(15)

# Save Top 15 descriptors
top15_features.to_csv(os.path.join(output_dir, "top15_descriptors.csv"))

X = X[top15_features.index]

print("Top features selected:", X.shape[1])

# -----------------------------
# 4. FIND BEST 4 DESCRIPTORS
# -----------------------------
best_score = -np.inf
best_combo = None

for combo in combinations(X.columns, 4):

    X_subset = X[list(combo)]

    model = LinearRegression()
    model.fit(X_subset, y)

    y_pred = model.predict(X_subset)

    r2 = r2_score(y, y_pred)
    q2 = cross_val_score(model, X_subset, y, cv=5, scoring='r2').mean()
    rmse = np.sqrt(mean_squared_error(y, y_pred))

    if q2 < 0.4:
        continue

    # External validation
    test_r2_scores = []
    test_rmse_scores = []

    for seed in range(20):
        X_train, X_test, y_train, y_test = train_test_split(
            X_subset, y, test_size=0.2, random_state=seed
        )

        model_ext = LinearRegression()
        model_ext.fit(X_train, y_train)

        y_test_pred = model_ext.predict(X_test)

        test_r2_scores.append(r2_score(y_test, y_test_pred))
        test_rmse_scores.append(np.sqrt(mean_squared_error(y_test, y_test_pred)))

    avg_test_r2 = np.mean(test_r2_scores)
    avg_test_rmse = np.mean(test_rmse_scores)

    score = (2 * avg_test_r2) + (2 * q2) + r2 - rmse - avg_test_rmse

    if score > best_score:
        best_score = score
        best_combo = combo
        best_model = model
        best_r2 = r2
        best_q2 = q2
        best_rmse = rmse
        best_test_r2 = avg_test_r2
        best_test_rmse = avg_test_rmse
        best_X = X_subset

# -----------------------------
# 5. SAVE BEST DESCRIPTORS
# -----------------------------
best_desc_df = pd.DataFrame({
    "Best_4_Descriptors": best_combo
})
best_desc_df.to_csv(os.path.join(output_dir, "best_4_descriptors.csv"), index=False)

# -----------------------------
# 6. RESULTS
# -----------------------------
print("\n✅ BEST 4 DESCRIPTORS:")
for d in best_combo:
    print(d)

print("\n📊 INTERNAL VALIDATION:")
print("R2  :", best_r2)
print("Q2  :", best_q2)
print("RMSE:", best_rmse)

print("\n📊 EXTERNAL VALIDATION:")
print("Test R2  :", best_test_r2)
print("Test RMSE:", best_test_rmse)

# -----------------------------
# 7. QSAR EQUATION
# -----------------------------
equation = f"{target} = {best_model.intercept_:.4f}"
for coef, name in zip(best_model.coef_, best_combo):
    equation += f" + ({coef:.4f} * {name})"

print("\n🧪 QSAR EQUATION:")
print(equation)

# Save summary
with open(os.path.join(output_dir, "model_summary.txt"), "w") as f:
    f.write("BEST 4 DESCRIPTORS:\n")
    for d in best_combo:
        f.write(f"{d}\n")

    f.write("\nINTERNAL VALIDATION:\n")
    f.write(f"R2  : {best_r2}\n")
    f.write(f"Q2  : {best_q2}\n")
    f.write(f"RMSE: {best_rmse}\n")

    f.write("\nEXTERNAL VALIDATION:\n")
    f.write(f"Test R2  : {best_test_r2}\n")
    f.write(f"Test RMSE: {best_test_rmse}\n")

    f.write("\nQSAR EQUATION:\n")
    f.write(equation + "\n")

# -----------------------------
# 8. PLOTS
# -----------------------------
y_pred = best_model.predict(best_X)
residuals = y - y_pred

# Observed vs Predicted
plt.figure()
plt.scatter(y, y_pred)
plt.plot([y.min(), y.max()], [y.min(), y.max()], linestyle='--')
plt.xlabel("Observed pIC50")
plt.ylabel("Predicted pIC50")
plt.title("Observed vs Predicted")
plt.grid()
plt.savefig(os.path.join(output_dir, "observed_vs_predicted.png"), dpi=300)
plt.close()

# Residual Plot
plt.figure()
plt.scatter(y_pred, residuals)
plt.axhline(0, linestyle='--')
plt.xlabel("Predicted")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.grid()
plt.savefig(os.path.join(output_dir, "residual_plot.png"), dpi=300)
plt.close()

# -----------------------------
# 9. WILLIAMS PLOT
# -----------------------------
X_np = best_X.values
X_int = np.column_stack((np.ones(X_np.shape[0]), X_np))

H = X_int @ np.linalg.inv(X_int.T @ X_int) @ X_int.T
leverage = np.diag(H)

std_residuals = residuals / np.std(residuals)

n = X_np.shape[0]
p = X_np.shape[1]
h_star = 3 * (p + 1) / n

plt.figure()
plt.scatter(leverage, std_residuals)
plt.axhline(3, linestyle='--')
plt.axhline(-3, linestyle='--')
plt.axvline(h_star, linestyle='--')
plt.xlabel("Leverage")
plt.ylabel("Standardized Residuals")
plt.title("Williams Plot")
plt.grid()
plt.savefig(os.path.join(output_dir, "williams_plot.png"), dpi=300)
plt.close()

# -----------------------------
# 10. APPLICABILITY DOMAIN
# -----------------------------
ad_table = pd.DataFrame({
    "Observed": y,
    "Predicted": y_pred,
    "Residual": residuals,
    "Std_Residual": std_residuals,
    "Leverage": leverage
})

ad_table["Outlier"] = ad_table["Std_Residual"].apply(lambda x: "Yes" if abs(x) > 3 else "No")
ad_table["High_Leverage"] = ad_table["Leverage"].apply(lambda x: "Yes" if x > h_star else "No")

ad_table.to_csv(os.path.join(output_dir, "applicability_domain.csv"), index=False)

# -----------------------------
# 11. SAVE PREDICTIONS
# -----------------------------
pd.DataFrame({
    "Observed": y,
    "Predicted": y_pred
}).to_csv(os.path.join(output_dir, "qsar_predictions.csv"), index=False)

print("\n✅ ALL TASKS COMPLETED SUCCESSFULLY")