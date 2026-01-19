import ray
import mlflow
import mlflow.pytorch
import torch
from model import SimpleModel
from ray_trainer import train_worker

NUM_WORKERS = 4

def main():
    ray.init(ignore_reinit_error=True)

    mlflow.set_experiment("ray_lakefs_training")

    with mlflow.start_run():
        mlflow.log_param("num_workers", NUM_WORKERS)

        futures = [
            train_worker.remote(i)
            for i in range(NUM_WORKERS)
        ]

        results = ray.get(futures)

        # Simple averaging of model weights
        final_model = SimpleModel()
        avg_state = {}

        for key in results[0]:
            avg_state[key] = sum(
                r[key] for r in results
            ) / len(results)

        final_model.load_state_dict(avg_state)

        mlflow.pytorch.log_model(
            final_model,
            artifact_path="model",
            registered_model_name="RayLakeFSModel"
        )

    ray.shutdown()

if __name__ == "__main__":
    main()
