# Register the best model in the MLflow Model Registry as "champion".
# Run from the project folder, after training/train_mlflow.py.

import mlflow

model_name = "smartshop-purchase-prediction"

# Find the run with the best cross-validation F1-score.
# The test set is not used to choose the model, only to evaluate it.
runs = mlflow.search_runs(
    experiment_names=[model_name],
    filter_string="metrics.cv_f1 > 0",
    order_by=["metrics.cv_f1 DESC"]
)
if runs.empty:
    raise ValueError("No run found. Run training/train_mlflow.py first.")
best_run = runs.iloc[0]

# Register its model and give it the "champion" alias
version = mlflow.register_model(f"runs:/{best_run['run_id']}/model", model_name)
mlflow.MlflowClient().set_registered_model_alias(model_name, "champion", version.version)

print("Champion:", best_run["tags.mlflow.runName"])
print("Version:", version.version)
print("Cross-validation F1-score:", round(best_run["metrics.cv_f1"], 4))
print("Test F1-score:", round(best_run["metrics.f1"], 4))
