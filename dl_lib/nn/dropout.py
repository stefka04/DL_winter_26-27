import torch

from dl_lib.nn.module import Module


class Dropout(Module):
    def __init__(self, p: float = 0.5):
        super().__init__()
        if p < 0 or p > 1:
            raise ValueError("p is outside [0, 1]")
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training is False or self.p == 0:
            return x

        if self.p == 1:
            return x * 0

        m = torch.rand_like(x) > self.p
        return (x * m) / (1 - self.p)
