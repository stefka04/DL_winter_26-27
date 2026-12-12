import torch

from dl_lib.activations import functional
from dl_lib.nn.module import Module


class Sigmoid(Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = functional.sigmoid(x.numpy())
        return torch.from_numpy(result)
