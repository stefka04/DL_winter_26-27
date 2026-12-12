import torch

from dl_lib.nn.activations import Sigmoid


def main() -> int:
    x = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0])
    sigmoid = Sigmoid()

    print(f"{x = }")
    print(f"{sigmoid(x) = }")

    return 0
