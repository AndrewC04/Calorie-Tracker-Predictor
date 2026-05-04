import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv("../data-preprocessing/cleaned_food_nutrient_data.csv")
# features we want to experiment KNN model with for calories prediction
FEATURES = ["protein", "carbs", "fat", "fiber", "sugar", "sodium"]
TARGET = "calories"

# clean data in case of any missing values in features or target
df = df.dropna(subset=FEATURES + [TARGET])

X = df[FEATURES].copy()
y = df[TARGET].copy()

# train/test split
# test_size=0.2 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# scale features
# so sodium (hundreds) doesn't overpower fiber (single digits)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# train baseline KNN with best K=5 (retrieved from knn_model.py tuning)
baseline_model = KNeighborsRegressor(n_neighbors=5, weights="distance")
baseline_model.fit(X_train_scaled, y_train)
y_pred_baseline = baseline_model.predict(X_test_scaled)

baseline_mae = mean_absolute_error(y_test, y_pred_baseline)
baseline_rmse = np.sqrt(mean_squared_error(y_test, y_pred_baseline))
baseline_r2 = r2_score(y_test, y_pred_baseline)

print("=" * 70)
print("FEATURE IMPORTANCE & ROBUSTNESS ANALYSIS")
print("=" * 70)
print(f"\nBASELINE KNN (K=5) Performance:")
print(f"MAE : {baseline_mae:.2f} kcal")
print(f"RMSE: {baseline_rmse:.2f} kcal")
print(f"R^2 : {baseline_r2:.4f}")



# Experiment 1: Feature Importance (removing one feature at a time)
print("\n===EXPERIMENT 1: FEATURE IMPORTANCE ANALYSIS===")
print("(Remove one feature at a time --> measure performance drop)")

feature_importance = []

for feature_to_remove in FEATURES:
    remaining_features = [f for f in FEATURES if f != feature_to_remove]
    
    X_train_reduced = X_train[remaining_features]
    X_test_reduced = X_test[remaining_features]
    
    scaler_reduced = StandardScaler()
    X_train_reduced_scaled = scaler_reduced.fit_transform(X_train_reduced)
    X_test_reduced_scaled = scaler_reduced.transform(X_test_reduced)
    
    model_reduced = KNeighborsRegressor(n_neighbors=5, weights="distance")
    model_reduced.fit(X_train_reduced_scaled, y_train)
    y_pred_reduced = model_reduced.predict(X_test_reduced_scaled)
    
    mae_reduced = mean_absolute_error(y_test, y_pred_reduced)
    rmse_reduced = np.sqrt(mean_squared_error(y_test, y_pred_reduced))
    r2_reduced = r2_score(y_test, y_pred_reduced)
    
    # calculating performance drops, how much worse without a feature
    mae_drop = mae_reduced - baseline_mae
    rmse_drop = rmse_reduced - baseline_rmse
    r2_drop = baseline_r2 - r2_reduced
    
    feature_importance.append({
        'feature': feature_to_remove,
        'mae_without': mae_reduced,
        'mae_drop': mae_drop,
        'rmse_without': rmse_reduced,
        'rmse_drop': rmse_drop,
        'r2_without': r2_reduced,
        'r2_drop': r2_drop
    })
    
    print(f"\nWithout '{feature_to_remove}':")
    print(f"MAE : {mae_reduced:.2f} kcal (↑ {mae_drop:.2f} vs baseline)")
    print(f"RMSE: {rmse_reduced:.2f} kcal (↑ {rmse_drop:.2f} vs baseline)")
    print(f"R^2 : {r2_reduced:.4f} (↓ {r2_drop:.4f} vs baseline)")

feature_importance_df = pd.DataFrame(feature_importance)
feature_importance_df = feature_importance_df.sort_values('mae_drop', ascending=False)

print("\nFeature Importance Ranking (by MAE impact):")
for idx, row in feature_importance_df.iterrows():
    print(f"{row['feature']:10s} --> MAE drop: {row['mae_drop']:+.2f} kcal " + 
          f"| R^2 drop: {row['r2_drop']:+.4f}")



# Experiment 2: Noise Robustness (adding varying noise percentage levels)
print("\n===EXPERIMENT 2: DIRTY DATA ROBUSTNESS (Add Gaussian Noise)===")

noise_levels = [0, 5, 10, 15]  
noise_results = []

for noise_pct in noise_levels:
    X_test_noisy = X_test_scaled.copy()
    
    if noise_pct > 0:
        # add ±noise_pct% Gaussian noise to features
        noise = np.random.normal(0, noise_pct/100, X_test_noisy.shape)
        X_test_noisy = X_test_noisy + noise
    
    y_pred_noisy = baseline_model.predict(X_test_noisy)
    
    mae_noisy = mean_absolute_error(y_test, y_pred_noisy)
    rmse_noisy = np.sqrt(mean_squared_error(y_test, y_pred_noisy))
    r2_noisy = r2_score(y_test, y_pred_noisy)
    
    mae_degradation = ((mae_noisy - baseline_mae) / baseline_mae) * 100
    
    noise_results.append({
        'noise_pct': noise_pct,
        'mae': mae_noisy,
        'rmse': rmse_noisy,
        'r2': r2_noisy,
        'mae_degradation_pct': mae_degradation
    })
    
    print(f"\nNoise ±{noise_pct}%:")
    print(f"MAE : {mae_noisy:.2f} kcal ({mae_degradation:+.1f}% degradation)")
    print(f"RMSE: {rmse_noisy:.2f} kcal")
    print(f"R^2 : {r2_noisy:.4f}")

noise_df = pd.DataFrame(noise_results)



# Experiment 3: Random Feature Removal (does performance degrade if dropping random features)
print("\n===EXPERIMENT 3: RANDOM FEATURE REMOVAL (Robustness Test)===")

np.random.seed(42)
random_removal_results = []

num_simulations = 100
for num_features_removed in [1, 2, 3]:
    maes = []
    r2s = []
    
    for sim in range(num_simulations):
        # randomly select features to remove
        features_to_keep = np.random.choice(FEATURES, 
                                            size=len(FEATURES) - num_features_removed, 
                                            replace=False)
        
        X_train_partial = X_train[features_to_keep]
        X_test_partial = X_test[features_to_keep]
        
        scaler_partial = StandardScaler()
        X_train_partial_scaled = scaler_partial.fit_transform(X_train_partial)
        X_test_partial_scaled = scaler_partial.transform(X_test_partial)
        
        model_partial = KNeighborsRegressor(n_neighbors=5, weights="distance")
        model_partial.fit(X_train_partial_scaled, y_train)
        y_pred_partial = model_partial.predict(X_test_partial_scaled)
        
        mae_partial = mean_absolute_error(y_test, y_pred_partial)
        r2_partial = r2_score(y_test, y_pred_partial)
        
        maes.append(mae_partial)
        r2s.append(r2_partial)
    
    avg_mae = np.mean(maes)
    std_mae = np.std(maes)
    avg_r2 = np.mean(r2s)
    std_r2 = np.std(r2s)
    
    random_removal_results.append({
        'num_removed': num_features_removed,
        'num_remaining': len(FEATURES) - num_features_removed,
        'avg_mae': avg_mae,
        'std_mae': std_mae,
        'avg_r2': avg_r2,
        'std_r2': std_r2,
        'simulations': num_simulations
    })
    
    print(f"\nRandomly removed {num_features_removed} feature(s) ({num_simulations} sims):")
    print(f"Avg MAE: {avg_mae:.2f} ± {std_mae:.2f} kcal")
    print(f"Avg R^2: {avg_r2:.4f} ± {std_r2:.4f}")

random_removal_df = pd.DataFrame(random_removal_results)



# EXPERIMENT 4: Food Type Comparison (observing accuracy by food category)
print("\n===EXPERIMENT 4: PERFORMANCE BY FOOD CATEGORY===")

# infer food categories from food_name
def categorize_food(food_name):
    food_name = food_name.lower()
    if any(word in food_name for word in ['bread', 'cracker', 'waffle', 'biscuit', 'bagel']):
        return 'Grains & Bread'
    elif any(word in food_name for word in ['chip', 'snack', 'jerky']):
        return 'Snacks'
    elif any(word in food_name for word in ['pie', 'pastry', 'cake']):
        return 'Desserts'
    else:
        return 'Other'

df['category'] = df['food_name'].apply(categorize_food)
X_test_with_cat = X_test.copy()
X_test_with_cat['category'] = df.loc[X_test.index, 'category'].values

# results dataframe with predictions
results = X_test.copy()
results['actual'] = y_test.values
results['predicted'] = y_pred_baseline
results['error'] = np.abs(results['actual'] - results['predicted'])
results['category'] = df.loc[X_test.index, 'category'].values

# performance by category
category_performance = []
for category in results['category'].unique():
    cat_data = results[results['category'] == category]
    mae_cat = mean_absolute_error(cat_data['actual'], cat_data['predicted'])
    rmse_cat = np.sqrt(mean_squared_error(cat_data['actual'], cat_data['predicted']))
    r2_cat = r2_score(cat_data['actual'], cat_data['predicted'])
    
    category_performance.append({
        'category': category,
        'count': len(cat_data),
        'mae': mae_cat,
        'rmse': rmse_cat,
        'r2': r2_cat
    })
    
    print(f"\n{category} ({len(cat_data)} samples):")
    print(f"MAE : {mae_cat:.2f} kcal")
    print(f"RMSE: {rmse_cat:.2f} kcal")
    print(f"R^2 : {r2_cat:.4f}")

category_df = pd.DataFrame(category_performance)

# saving CSV results for all experiments
print("\n===Saving results to CSV files...===")

feature_importance_df.to_csv("csv_results/feature_importance.csv", index=False)
print("feature_importance.csv saved")

noise_df.to_csv("csv_results/noise_robustness.csv", index=False)
print("noise_robustness.csv saved")

random_removal_df.to_csv("csv_results/random_feature_removal.csv", index=False)
print("random_feature_removal.csv saved")

category_df.to_csv("csv_results/performance_by_category.csv", index=False)
print("performance_by_category.csv saved")

# saving detailed predictions with errors for visualizations
results.to_csv("csv_results/detailed_predictions_with_errors.csv", index=False)
print("detailed_predictions_with_errors.csv saved")

# summary of key insights
print("\n===KEY INSIGHTS===")

most_important_feature = feature_importance_df.iloc[0]['feature']
most_important_impact = feature_importance_df.iloc[0]['mae_drop']

print(f"\nMost Important Feature: {most_important_feature}")
print(f"--> Removing it increases error by {most_important_impact:.2f} kcal ({(most_important_impact/baseline_mae)*100:.1f}%)")

least_important_feature = feature_importance_df.iloc[-1]['feature']
least_important_impact = feature_importance_df.iloc[-1]['mae_drop']

print(f"\nLeast Important Feature: {least_important_feature}")
print(f"--> Removing it increases error by {least_important_impact:.2f} kcal ({(least_important_impact/baseline_mae)*100:.1f}%)")

noise_15 = noise_df[noise_df['noise_pct'] == 15].iloc[0]
noise_degradation_15 = noise_15['mae_degradation_pct']

print(f"\nNoise Robustness (±15% noise):")
print(f"   --> Model degrades by {noise_degradation_15:.1f}% in MAE")
if noise_degradation_15 < 10:
    print(f"   Model is ROBUST to noise (< 10% degradation)")
else:
    print(f"   Model is SENSITIVE to noise (> 10% degradation)")

best_category = category_df.loc[category_df['mae'].idxmin()]
worst_category = category_df.loc[category_df['mae'].idxmax()]

print(f"\nPerformance Varies by Category:")
print(f"Best :  {best_category['category']} (MAE: {best_category['mae']:.2f} kcal)")
print(f"Worst: {worst_category['category']} (MAE: {worst_category['mae']:.2f} kcal)")