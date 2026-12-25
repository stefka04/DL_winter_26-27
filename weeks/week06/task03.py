import matplotlib.pyplot as plt
import torch

from dl_lib.optim.optimizers import SGD


def f(x: torch.Tensor) -> torch.Tensor:
    return x**4 + x**3 - 5 * x**2


def main() -> int:
    x = torch.tensor([2.0], requires_grad=True)
    sgd = SGD([x], lr=0.02)
    opt_x = []
    opt_y = []
    steps = 100
    for _ in range(steps):
        sgd.zero_grad()

        y = f(x)
        opt_y.append(y.item())
        opt_x.append(x.item())

        y.backward()
        sgd.step()

    print(f"Plain SGD final x: {x.item():.4f}, f(x) = {opt_y[steps - 1]:.4f}")
    figure, axis = plt.subplots()
    x_val = torch.linspace(-3.0, 2.5, 100)
    y_val = f(x_val)
    axis.plot(x_val, y_val, label="f(x) = x^4 + x^3 - 5x^2")
    axis.plot(opt_x, opt_y, label="SGD (momentum=0.0)")
    axis.scatter(opt_x, opt_y, s=10)
    axis.legend()
    axis.set_title("Plain SGD trajectory trapped in a local minimum")
    axis.set_xlabel("x")
    axis.set_ylabel("f(x)")
    figure.tight_layout()

    plt.show()

    # figure.savefig("results/w06_task03_plain_sgd_trapped_in_local_min.png")
    return 0
