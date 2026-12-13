import torch

from dl_lib.activations import functional
from dl_lib.nn.module import Module


class Sigmoid(Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = functional.sigmoid(x.numpy())
        return torch.from_numpy(result)


class Tanh(Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = functional.tanh(x.numpy())
        return torch.from_numpy(result)


class ReLU(Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = functional.relu(x.numpy())
        return torch.from_numpy(result)


class LeakyReLU(Module):
    def __init__(self, negative_slope: float = 0.01):
        self.negative_slope = negative_slope

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tensor(
            [x_i * self.negative_slope if x_i < 0 else x_i for x_i in x]
        )
