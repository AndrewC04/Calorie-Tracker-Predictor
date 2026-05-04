import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def create_visualizations():
    # Setup output directory
    output_dir = "../visualizations"
    os.makedirs(output_dir, exist_ok=True)
    
    # Set a nice style for all plots
    sns.set_theme(style="whitegrid")
    
    print("Generating Model Comparison Chart...")
    # 1. Model Comparison (Bar Chart)
    try:
        df_knn = pd.read_csv("knn_predictions.csv")
        df_lr = pd.read_csv("linear_regression_predictions.csv")
        df_base = pd.read_csv("formula_baseline_predictions.csv")
        
        def get_metrics(df):
            mae = mean_absolute_error(df["actual"], df["predicted"])
            rmse = np.sqrt(mean_squared_error(df["actual"], df["predicted"]))
            r2 = r2_score(df["actual"], df["predicted"])
            return mae, rmse, r2
            
        knn_m = get_metrics(df_knn)
        lr_m = get_metrics(df_lr)
        base_m = get_metrics(df_base)
        
        models = ["Formula Baseline", "Linear Regression", "KNN"]
        maes = [base_m[0], lr_m[0], knn_m[0]]
        rmses = [base_m[1], lr_m[1], knn_m[1]]
        
        x = np.arange(len(models))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(10, 6))
        rects1 = ax.bar(x - width/2, maes, width, label='MAE (Average Error)', color='skyblue')
        rects2 = ax.bar(x + width/2, rmses, width, label='RMSE (Penalty for Large Errors)', color='lightcoral')
        
        ax.set_ylabel('Error in Calories (kcal)', fontsize=12, fontweight='bold')
        ax.set_title('Model Performance Comparison (Lower is Better)', fontsize=16, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=12, fontweight='bold')
        ax.legend()
        
        # Add values on top of bars
        for rect in rects1 + rects2:
            height = rect.get_height()
            ax.annotate(f'{height:.1f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom')

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "1_model_comparison.png"), dpi=300)
        plt.close()
    except Exception as e:
        print(f"Skipping Model Comparison: {e}")

    print("Generating Predicted vs Actual Plot...")
    # 2. Predicted vs Actual Scatter Plot (KNN)
    try:
        plt.figure(figsize=(8, 8))
        plt.scatter(df_knn["actual"], df_knn["predicted"], alpha=0.4, color='darkorange', edgecolor='w')
        
        # Perfect prediction line
        min_val = min(df_knn["actual"].min(), df_knn["predicted"].min())
        max_val = max(df_knn["actual"].max(), df_knn["predicted"].max())
        plt.plot([min_val, max_val], [min_val, max_val], 'k--', lw=2, label="Perfect Prediction Line")
        
        plt.xlabel("Actual Calories", fontsize=12, fontweight='bold')
        plt.ylabel("Predicted Calories (KNN)", fontsize=12, fontweight='bold')
        plt.title(f"Predicted vs Actual Calories (KNN Model)\nR² = {knn_m[2]:.2f}", fontsize=16, fontweight='bold')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "2_predicted_vs_actual_knn.png"), dpi=300)
        plt.close()
    except Exception as e:
        print(f"Skipping Predicted vs Actual: {e}")

    print("Generating Feature Importance Chart...")
    # 3. Feature Importance Bar Chart
    try:
        df_feat = pd.read_csv("csv_results/feature_importance.csv")
        # Ensure we only plot positive drops, or sort properly
        df_feat = df_feat.sort_values("mae_drop", ascending=False)
        
        plt.figure(figsize=(10, 6))
        sns.barplot(x="mae_drop", y="feature", data=df_feat, hue="feature", dodge=False, palette="viridis")
        plt.xlabel("Increase in Error when Removed (MAE Drop in kcal)", fontsize=12, fontweight='bold')
        plt.ylabel("Nutrient Feature", fontsize=12, fontweight='bold')
        plt.title("Feature Importance: Which Nutrient Matters Most?", fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "3_feature_importance.png"), dpi=300)
        plt.close()
    except Exception as e:
        print(f"Skipping Feature Importance: {e}")
        
    print("Generating Noise Robustness Chart...")
    # 4. Noise Robustness Line Plot
    try:
        df_noise = pd.read_csv("csv_results/noise_robustness.csv")
        
        plt.figure(figsize=(10, 6))
        plt.plot(df_noise["noise_pct"], df_noise["mae"], marker='o', markersize=10, lw=3, color='crimson')
        
        # Annotate points
        for i, row in df_noise.iterrows():
            plt.annotate(f"{row['mae']:.1f}", 
                         (row["noise_pct"], row["mae"]), 
                         textcoords="offset points", 
                         xytext=(0,10), ha='center')

        plt.xlabel("Noise Injected in Data (%)", fontsize=12, fontweight='bold')
        plt.ylabel("Mean Absolute Error (kcal)", fontsize=12, fontweight='bold')
        plt.title("Model Robustness: Simulating Real-World Dirty Data", fontsize=16, fontweight='bold')
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.xticks(df_noise["noise_pct"])
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "4_noise_robustness.png"), dpi=300)
        plt.close()
    except Exception as e:
        print(f"Skipping Noise Robustness: {e}")
        
    print("Generating Residual Plots...")
    # 5. Residual Plots
    try:
        residuals = df_knn["predicted"] - df_knn["actual"]
        
        # Plot 1: Residual Distribution (Histogram)
        plt.figure(figsize=(8, 6))
        sns.histplot(residuals, kde=True, color='purple', bins=30)
        plt.axvline(0, color='k', linestyle='--', lw=2, label="Zero Error")
        plt.xlabel("Residual Error (Predicted - Actual kcal)", fontsize=12, fontweight='bold')
        plt.ylabel("Frequency of Meals", fontsize=12, fontweight='bold')
        plt.title("Residual Distribution (Where the model makes mistakes)", fontsize=16, fontweight='bold')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "5_residual_distribution.png"), dpi=300)
        plt.close()
        
        # Plot 2: Residuals vs Predicted
        plt.figure(figsize=(8, 6))
        plt.scatter(df_knn["predicted"], residuals, alpha=0.4, color='purple', edgecolor='w')
        plt.axhline(0, color='k', linestyle='--', lw=2, label="Zero Error")
        plt.xlabel("Predicted Calories (kcal)", fontsize=12, fontweight='bold')
        plt.ylabel("Residual Error (Predicted - Actual kcal)", fontsize=12, fontweight='bold')
        plt.title("Residuals vs. Predicted Values (KNN)", fontsize=16, fontweight='bold')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "6_residuals_vs_predicted.png"), dpi=300)
        plt.close()
    except Exception as e:
        print(f"Skipping Residual Plot: {e}")
        
    print("Generating Correlation Heatmap...")
    # 6. Correlation Heatmap
    try:
        df_clean = pd.read_csv("../data-preprocessing/cleaned_food_nutrient_data.csv")
        features = ["calories", "protein", "fat", "carbs", "fiber", "sugar", "sodium"]
        corr_matrix = df_clean[features].corr()
        
        plt.figure(figsize=(10, 8))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=True, cmap="coolwarm", vmin=-1, vmax=1, fmt=".2f",
                    linewidths=0.5, annot_kws={"size": 12})
        plt.title("Nutrient vs. Calories Correlation Heatmap", fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "7_correlation_heatmap.png"), dpi=300)
        plt.close()
    except Exception as e:
        print(f"Skipping Correlation Heatmap: {e}")
        
    print(f"\n✅ All visualizations generated! Check the '{os.path.abspath(output_dir)}' folder.")

if __name__ == "__main__":
    create_visualizations()
