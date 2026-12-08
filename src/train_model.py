
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json

from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "modeling_dataset.csv"
MODEL_DIR = BASE_DIR / "models"
GRAPH_DIR = BASE_DIR / "graphs"

MODEL_DIR.mkdir(exist_ok=True)
GRAPH_DIR.mkdir(exist_ok=True)

print("Loading processed dataset...")

df = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)

X = df.drop(columns=["target"])
y = df["target"]

# Chronological 80:20 train-test split
split = int(len(df) * 0.8)

X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Four algorithms
models = {
    "Linear Regression": LinearRegression(),

    "Polynomial Regression": make_pipeline(
        PolynomialFeatures(degree=2, include_bias=False),
        LinearRegression()
    ),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=12,
        min_samples_leaf=2,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42
    )
}

results = []
predictions = {}

print("\nTraining models...")

for name, model in models.items():

    print("Training:", name)

    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    predictions[name] = pred

    mae = mean_absolute_error(y_test, pred)
    mse = mean_squared_error(y_test, pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, pred)

    results.append({
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    })

# Results table
results_df = pd.DataFrame(results)
results_df.to_csv(MODEL_DIR / "model_results.csv", index=False)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

# Select model using lowest RMSE
best_name = results_df.loc[
    results_df["RMSE"].idxmin(), "Model"
]

best_model = models[best_name]

joblib.dump(best_model, MODEL_DIR / "best_model.pkl")

with open(MODEL_DIR / "best_model_name.txt", "w") as f:
    f.write(best_name)

print("\nBest Model:", best_name)

# Save actual vs predicted values
best_predictions = predictions[best_name]

prediction_df = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": best_predictions
}, index=y_test.index)

prediction_df.to_csv(MODEL_DIR / "test_predictions.csv")

# Actual vs predicted graph
plt.figure(figsize=(7, 6))
plt.scatter(y_test, best_predictions, alpha=0.3)

low = min(y_test.min(), best_predictions.min())
high = max(y_test.max(), best_predictions.max())

plt.plot([low, high], [low, high], "r--")
plt.xlabel("Actual Consumption")
plt.ylabel("Predicted Consumption")
plt.title(f"Actual vs Predicted - {best_name}")
plt.tight_layout()
plt.savefig(GRAPH_DIR / "actual_vs_predicted.png")
plt.close()

# Residual plot
residuals = y_test.values - best_predictions

plt.figure(figsize=(8, 5))
plt.scatter(best_predictions, residuals, alpha=0.3)
plt.axhline(0, color="red", linestyle="--")
plt.xlabel("Predicted Consumption")
plt.ylabel("Residuals")
plt.title("Residual Analysis")
plt.tight_layout()
plt.savefig(GRAPH_DIR / "residual_plot.png")
plt.close()

# Model comparison graphs
for metric in ["MAE", "RMSE", "R2"]:

    plt.figure(figsize=(8, 5))
    sns.barplot(data=results_df, x="Model", y=metric)

    plt.title(f"Model Comparison - {metric}")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / f"model_comparison_{metric.lower()}.png")
    plt.close()

# Random Forest feature importance
rf = models["Random Forest"]

importance = pd.Series(
    rf.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

plt.figure(figsize=(9, 6))
importance.sort_values().plot(kind="barh")
plt.title("Random Forest Feature Importance")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(GRAPH_DIR / "feature_importance.png")
plt.close()

importance.to_csv(MODEL_DIR / "feature_importance.csv")

# Save metrics for dashboard
best_row = results_df.loc[results_df["Model"] == best_name].iloc[0]

with open(MODEL_DIR / "metrics.json", "w") as f:
    json.dump({
        "best_model": best_name,
        "MAE": float(best_row["MAE"]),
        "MSE": float(best_row["MSE"]),
        "RMSE": float(best_row["RMSE"]),
        "R2": float(best_row["R2"])
    }, f, indent=4)

print("\nTraining completed!")
print("Best Model:", best_name)
print("R2 Score:", round(best_row["R2"] * 100, 2), "%")
print("All graphs generated successfully.")
