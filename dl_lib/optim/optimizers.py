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
