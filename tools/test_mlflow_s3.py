import mlflow
import tempfile
import os

# Test MLflow with S3 artifact store
mlflow.set_tracking_uri("http://localhost:5001")
mlflow.set_experiment("test-s3-artifacts")

with mlflow.start_run(run_name="test_run"):
    # Log a parameter
    mlflow.log_param("test_param", "test_value")
    
    # Log a metric
    mlflow.log_metric("test_metric", 0.99)
    
    # Test artifact logging
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as f:
        f.write("Test artifact content")
        temp_file = f.name
    
    try:
        mlflow.log_artifact(temp_file, "test_artifacts")
        print("✓ Artifact logging successful!")
        print(f"Run ID: {mlflow.active_run().info.run_id}")
        print(f"Artifact URI: {mlflow.get_artifact_uri()}")
    finally:
        os.unlink(temp_file)

print("\nMLflow S3 integration test passed!")
