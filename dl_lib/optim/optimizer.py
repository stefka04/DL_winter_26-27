from abc import ABC, abstractmethod

import torch


class Optimizer(ABC):
    def __init__(self, params: list[torch.Tensor], lr: float):
        self.params = params
        self.lr = lr

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad = torch.tensor(torch.zeros_like(p))

    @abstractmethod
    def step(self) -> None:  # pragma: no cover
        pass
