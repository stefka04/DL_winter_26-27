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
                    p -= self.lr * (
                        p.grad / (torch.sqrt(self.accumulators[idx]) + self.eps)
                    )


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
                    p -= self.lr * (
                        p.grad / (torch.sqrt(self.accumulators[idx]) + self.eps)
                    )


class Adam(Optimizer):
    def __init__(
        self,
        params: list[torch.Tensor],
        lr: float,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        super().__init__(params, lr)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.m = [torch.zeros_like(p) for p in params]
        self.v = [torch.zeros_like(p) for p in params]
        self.t = 0

    def step(self) -> None:
        self.t += 1
        with torch.no_grad():
            for idx, p in enumerate(self.params):
                decayed_grad = self.weight_decay * p
                if p.grad is not None:
                    decayed_grad += p.grad

                self.m[idx] = self.beta1 * self.m[idx] + (1 - self.beta1) * decayed_grad
                self.v[idx] = (
                    self.beta2 * self.v[idx] + (1 - self.beta2) * decayed_grad**2
                )

                m_hat = self.m[idx] / (1 - self.beta1**self.t)
                v_hat = self.v[idx] / (1 - self.beta2**self.t)

                p -= self.lr * (m_hat / (torch.sqrt(v_hat) + self.eps))


class AdamW(Adam):
    def __init__(
        self,
        params: list[torch.Tensor],
        lr: float,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        super().__init__(params, lr, beta1, beta2, eps, weight_decay)

    def step(self) -> None:
        self.t += 1
        with torch.no_grad():
            for idx, p in enumerate(self.params):
                self.m[idx] = self.beta1 * self.m[idx]
                self.v[idx] = self.beta2 * self.v[idx]
                if p.grad is not None:
                    self.m[idx] += (1 - self.beta1) * p.grad
                    self.v[idx] += (1 - self.beta2) * p.grad**2

                m_hat = self.m[idx] / (1 - self.beta1**self.t)
                v_hat = self.v[idx] / (1 - self.beta2**self.t)

                p.copy_(
                    (1 - self.lr * self.weight_decay) * p
                    - self.lr * (m_hat / (torch.sqrt(v_hat) + self.eps))
                )
