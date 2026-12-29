import torch

from dl_lib.nn.module import Module


class BatchNorm1d(Module):
    def __init__(self, num_features: int, eps: float = 1e-5, momentum=0.1):
        super().__init__()
        self.eps = eps
        self.momentum = momentum
        self.gamma = torch.ones(num_features, requires_grad=True)
        self.beta = torch.zeros(num_features, requires_grad=True)
        self.running_mean = torch.zeros(num_features)
        self.running_var = torch.ones(num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            batch_mean = x.mean(dim=0)
            batch_variance = x.var(dim=0, unbiased=False)
            with torch.no_grad():
                self.running_mean = (
                    1 - self.momentum
                ) * self.running_mean + self.momentum * batch_mean
                unbiased_var = x.var(dim=0, unbiased=True)
                self.running_var = (
                    1 - self.momentum
                ) * self.running_var + self.momentum * unbiased_var

            return (
                self.gamma * (x - batch_mean) / torch.sqrt(batch_variance + self.eps)
                + self.beta
            )

        else:
            return (
                self.gamma
                * (x - self.running_mean)
                / torch.sqrt(self.running_var + self.eps)
                + self.beta
            )

    def parameters(self):
        return [self.gamma, self.beta]


class LayerNorm(Module):
    def __init__(self, normalized_shape: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = torch.ones(normalized_shape, requires_grad=True)
        self.beta = torch.zeros(normalized_shape, requires_grad=True)
        self.running_mean = torch.zeros(normalized_shape)
        self.running_var = torch.ones(normalized_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_examples_mean = x.mean(dim=-1, keepdim=True)
        batch_examples_variance = x.var(dim=-1, unbiased=False, keepdim=True)

        return (
            self.gamma
            * (x - batch_examples_mean)
            / torch.sqrt(batch_examples_variance + self.eps)
            + self.beta
        )

    def parameters(self):
        return [self.gamma, self.beta]
