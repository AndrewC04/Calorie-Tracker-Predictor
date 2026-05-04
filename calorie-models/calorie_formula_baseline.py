
# Atwater formula baseline
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_PATH = "../data-preprocessing/cleaned_food_nutrient_data.csv"

df = pd.read_csv(DATA_PATH)

# Drop rows missing any required column
df = df.dropna(subset=["protein", "carbs", "fat", "calories"])

# Atwater formula prediction
df["formula_predicted"] = (df["protein"] * 4) + (df["carbs"] * 4) + (df["fat"] * 9)

actual = df["calories"]
predicted = df["formula_predicted"]

mae = mean_absolute_error(actual, predicted)
rmse = np.sqrt(mean_squared_error(actual, predicted))
r2 = r2_score(actual, predicted)

print("=== Atwater Formula Baseline ===")
print(f"Samples evaluated : {len(df)}")
print(f"MAE               : {mae:.2f} kcal")
print(f"RMSE              : {rmse:.2f} kcal")
print(f"R²                : {r2:.4f}")

output = df[["fdc_id", "food_name", "calories", "formula_predicted"]].copy()
output.rename(columns={"calories": "actual", "formula_predicted": "predicted"}, inplace=True)
output["model"] = "formula_baseline"
output.to_csv("formula_baseline_predictions.csv", index=False)
print("\nPredictions saved to formula_baseline_predictions.csv")
