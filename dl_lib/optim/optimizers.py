from math import sqrt

import torch

from dl_lib.optim.optimizer import Optimizer


class SGD(Optimizer):
    def __init__(self, params: list[torch.Tensor], lr: float, momentum: float = 0.0):
        super().__init__(params, lr)
        self.momentum = momentum
        self.velocities = [torch.zeros_like(p) for p in params]

    def step(self) -> None:
        with torch.no_grad():
            for idx, p in enumerate(self.params):
                if p.grad is not None:
                    self.velocities[idx] = self.momentum * self.velocities[idx] + p.grad
                    p -= self.lr * self.velocities[idx]


class AdaGrad(Optimizer):
    def __init__(self, params: list[torch.Tensor], lr: float, eps: float = 1e-10):
        super().__init__(params, lr)
        self.eps = eps
        self.accumulators = [torch.zeros_like(p) for p in params]

    def step(self) -> None:
        with torch.no_grad():
            for idx, p in enumerate(self.params):
                if p.grad is not None:
                    self.accumulators[idx] += p.grad**2
                    p -= self.lr * (p.grad / sqrt(self.accumulators[idx]) + self.eps)


class RMSprop(Optimizer):
    def __init__(
        self,
        params: list[torch.Tensor],
        lr: float,
        alpha: float = 0.99,
        eps: float = 1e-8,
    ):
        super().__init__(params, lr)
        self.alpha = alpha
        self.eps = eps
        self.accumulators = [torch.zeros_like(p) for p in params]

    def step(self) -> None:
        with torch.no_grad():
            for idx, p in enumerate(self.params):
                if p.grad is not None:
                    self.accumulators[idx] = (
                        self.alpha * self.accumulators[idx]
                        + (1 - self.alpha) * p.grad**2
                    )
                    p -= self.lr * (p.grad / sqrt(self.accumulators[idx]) + self.eps)
