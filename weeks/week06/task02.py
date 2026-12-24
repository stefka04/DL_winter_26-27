import torch

from dl_lib.optim.optimizers import SGD


def main() -> int:
    p = torch.tensor([1.0, 2.0])
    p.grad = torch.tensor([1.0, 2.0])
    sgd = SGD([p], lr=0.01)
    print(f"Before step: {p = }")
    sgd.step()
    print(f"After step: {p = }")

    return 0
