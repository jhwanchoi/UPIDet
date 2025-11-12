import mlflow

# Test MLflow connection
mlflow.set_tracking_uri("http://localhost:5001")

# List experiments
experiments = mlflow.search_experiments()
print(f"Found {len(experiments)} experiments")
for exp in experiments:
    print(f"  - {exp.name} (ID: {exp.experiment_id})")

print("\nMLflow connection successful!")
