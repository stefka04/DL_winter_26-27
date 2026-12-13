import torch

from dl_lib.nn.activations import ReLU, Tanh
from dl_lib.nn.sequential import Sequential


def main() -> int:
    x = torch.tensor([-2.0, 2.0])
    sequential = Sequential(ReLU(), Tanh())

    print(f"{x = }")
    print(f"{sequential(x) = }")

    return 0
