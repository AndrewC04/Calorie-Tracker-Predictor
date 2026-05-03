# Linear Regression Model
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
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

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("=== Linear Regression Model ===")
print(f"Train samples : {len(X_train)}")
print(f"Test samples  : {len(X_test)}")
print(f"MAE           : {mae:.2f} kcal")
print(f"RMSE          : {rmse:.2f} kcal")
print(f"R²            : {r2:.4f}")

print("\nLearned coefficients:")
for feat, coef in zip(FEATURES, model.coef_):
    print(f"  {feat:<10}: {coef:.4f}")
print(f"  intercept  : {model.intercept_:.4f}")

results = X_test.copy()
results["actual"] = y_test.values
results["predicted"] = y_pred
results["model"] = "linear_regression"
results.to_csv("linear_regression_predictions.csv", index=False)
print("\nPredictions saved to linear_regression_predictions.csv")
