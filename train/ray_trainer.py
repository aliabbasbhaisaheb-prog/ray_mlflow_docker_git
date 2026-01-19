import torch
import mlflow
import ray
from model import SimpleModel
from dataset import get_dataloader

@ray.remote
def train_worker(worker_id, epochs=5):
    model = SimpleModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    dataloader = get_dataloader()

    for epoch in range(epochs):
        total_loss = 0
        for x, y in dataloader:
            optimizer.zero_grad()
            out = model(x)
            loss = torch.nn.functional.cross_entropy(out, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        mlflow.log_metric(
            f"worker_{worker_id}_loss",
            total_loss,
            step=epoch
        )

    return model.state_dict()
