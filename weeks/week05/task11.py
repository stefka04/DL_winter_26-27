import torch

from dl_lib.nn.activations import Tanh


def main() -> int:
    x = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0])
    tanh = Tanh()

    print(f"{x = }")
    print(f"{tanh(x) = }")

    return 0
