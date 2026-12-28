import torch

from dl_lib.nn.activations import Tanh
from dl_lib.nn.module import Module
from dl_lib.nn.sequential import Sequential


class LinearLayer(Module):
    def __init__(self, n_input: int, n_output: int):
        super().__init__()
        self.w = torch.randn(n_input, n_output, requires_grad=True)
        self.b = torch.randn(n_output, requires_grad=True)

    def forward(self, x):
        return x @ self.w + self.b

    def parameters(self):
        return [self.w, self.b]


def main() -> int:
    outer = Sequential(
        LinearLayer(10, 64), Tanh(), LinearLayer(64, 64), Tanh(), LinearLayer(64, 1)
    )

    print(
        f"Before eval: {outer.training = }, inner.training = {outer.modules[0].training}"
    )

    outer.eval()

    print(
        f"After eval: {outer.training = }, inner.training = {outer.modules[0].training}"
    )

    outer.train()
    print(
        f"After train: {outer.training = }, inner.training = {outer.modules[0].training}"
    )
    return 0
