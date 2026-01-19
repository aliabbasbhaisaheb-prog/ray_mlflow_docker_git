import torch
from torch.utils.data import DataLoader, TensorDataset

def get_dataloader(batch_size=32):
    X = torch.randn(1000, 10)
    y = torch.randint(0, 2, (1000,))
    print("Hi")
    dataset = TensorDataset(X, y)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)
