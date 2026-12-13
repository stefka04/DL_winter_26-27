import torch

from dl_lib.nn.activations import ReLU
from dl_lib.nn.module import Module
from dl_lib.nn.sequential import Sequential


class Typical_Module(Module):
    def __init__(self, x_dim: int, y_dim: int):
        self.weights = torch.randn(x_dim, y_dim)
        self.bias = torch.randn(y_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weights + self.bias

    def parameters(self) -> list:
        return [self.weights, self.bias]


def main() -> int:
    sequential = Sequential(Typical_Module(3, 4), ReLU(), Typical_Module(4, 2))
    params = sequential.parameters()

    print(f"number of learnable tensors = {len(params)}")

    for i in range(len(params)):
        print(f"params[{i}].shape = {params[i].shape}")
    return 0
