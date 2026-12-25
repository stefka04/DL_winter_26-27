import numpy as np
import torch

from dl_lib.optim.optimizers import SGD


def f(x: torch.Tensor) -> torch.Tensor:
    return x**4 + x**3 - 5 * x**2


def optimize(lr: float, momentum: float, opt_x: list, opt_y: list) -> None:
    x = torch.tensor([2.0], requires_grad=True)
    sgd = SGD([x], lr, momentum)
    steps = 100
    for _ in range(steps):
        sgd.zero_grad()

        y = f(x)
        opt_y.append(y.item())
        opt_x.append(x.item())

        y.backward()
        sgd.step()


def main() -> int:
    rng = np.random.default_rng(seed=42)
    print("    lr     momentum     final x       f(x)")
    best_config = None
    for _ in range(8):
        lr = rng.uniform(0.01, 0.05)
        momentum = rng.uniform(0.1, 1.0)
        res_x = []
        res_y = []
        optimize(lr, momentum, res_x, res_y)
        print(
            f"{lr:.4f}      {momentum:.4f}       {res_x[-1]:.4f}        {res_y[-1]:.4f}"
        )

        if best_config is None or res_y[-1] < best_config[-1]:
            best_config = (lr, momentum, res_x[-1], res_y[-1])

    if best_config is not None:
        print(
            f"Best config: {best_config[0]:.4f}, momentum={best_config[1]:.4f} -> x={best_config[2]:.4f}, f(x)={best_config[3]:.4f}"
        )

    return 0
