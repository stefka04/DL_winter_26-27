import torch

from dl_lib.nn.activations import ReLU


def main() -> int:
    x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
    relu = ReLU()

    print(f"{x = }")
    print(f"{relu(x) = }")

    return 0
