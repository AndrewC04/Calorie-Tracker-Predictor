# KNN model to predict calories from nutritional info
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_PATH = "../data-preprocessing/cleaned_food_nutrient_data.csv"

df = pd.read_csv(DATA_PATH)

FEATURES = ["protein", "carbs", "fat", "fiber", "sugar", "sodium"]
TARGET = "calories"

df = df.dropna(subset=FEATURES + [TARGET])

X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# scale features so sodium (hundreds) doesn't overpower fiber (single digits)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# try K from 1 to 30 and pick whichever gives the lowest cross-val error
k_values = range(1, 31)
cv_scores = []
for k in k_values:
    knn = KNeighborsRegressor(n_neighbors=k, weights="distance")
    scores = cross_val_score(knn, X_train_scaled, y_train, cv=5, scoring="neg_mean_absolute_error")
    cv_scores.append(-scores.mean())

best_k = k_values[np.argmin(cv_scores)]
print(f"Cross-validation MAE by K:")
for k, score in zip(k_values, cv_scores):
    marker = " <-- best" if k == best_k else ""
    print(f"  K={k:2d}: {score:.2f} kcal{marker}")

# elbow plot so we can visually see where adding more neighbors stops helping
plt.figure(figsize=(9, 5))
plt.plot(list(k_values), cv_scores, marker="o", linewidth=2, color="steelblue")
plt.axvline(best_k, color="red", linestyle="--", label=f"Best K = {best_k}")
plt.xlabel("K (number of neighbors)")
plt.ylabel("Cross-val MAE (kcal)")
plt.title("KNN Elbow Plot — K vs. Cross-Validation Error")
plt.legend()
plt.tight_layout()
plt.savefig("knn_elbow_plot.png", dpi=150)
plt.show()
print("Elbow plot saved to knn_elbow_plot.png")

# retrain on the full training set using the best K we found
model = KNeighborsRegressor(n_neighbors=best_k, weights="distance")
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"\n=== KNN Regression Model (K={best_k}) ===")
print(f"Train samples : {len(X_train)}")
print(f"Test samples  : {len(X_test)}")
print(f"MAE           : {mae:.2f} kcal")
print(f"RMSE          : {rmse:.2f} kcal")
print(f"R²            : {r2:.4f}")

# save in the same format as the other models so they're easy to compare
results = X_test.copy()
results["actual"] = y_test.values
results["predicted"] = y_pred
results["model"] = "knn"
results.to_csv("knn_predictions.csv", index=False)
print("\nPredictions saved to knn_predictions.csv")

# predict calories for foods we've never seen before
print("\n=== Predicting Calories for Unknown Foods ===")

unknown_foods = {
    "Mystery grain bowl":      {"protein": 12, "carbs": 55, "fat": 8,  "fiber": 6,  "sugar": 4,  "sodium": 410},
    "Unknown protein bar":     {"protein": 20, "carbs": 30, "fat": 10, "fiber": 3,  "sugar": 18, "sodium": 180},
    "Unbranded salad dressing":{"protein": 1,  "carbs": 5,  "fat": 14, "fiber": 0,  "sugar": 4,  "sodium": 320},
}

for food_name, nutrients in unknown_foods.items():
    input_df = pd.DataFrame([nutrients])[FEATURES]
    input_scaled = scaler.transform(input_df)
    predicted_cal = model.predict(input_scaled)[0]

    # show which real foods the model leaned on to make this guess
    distances, indices = model.kneighbors(input_scaled, n_neighbors=best_k)
    neighbor_names = df.iloc[X_train.index[indices[0]]]["food_name"].values
    neighbor_cals  = y_train.iloc[indices[0]].values

    print(f"\nFood: {food_name}")
    print(f"  Input: {nutrients}")
    print(f"  Predicted calories: {predicted_cal:.1f} kcal")
    print(f"  Top-3 nearest neighbors:")
    for i in range(min(3, best_k)):
        print(f"    [{i+1}] {neighbor_names[i][:60]:<60} {neighbor_cals[i]:.0f} kcal")

