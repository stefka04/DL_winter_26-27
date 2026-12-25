import matplotlib.pyplot as plt
import torch

from dl_lib.optim.optimizers import SGD


def f(x: torch.Tensor) -> torch.Tensor:
    return x**4 + x**3 - 5 * x**2


def f2(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return 10 * x**2 + 0.1 * y**2


def train(x: torch.Tensor, sgd: SGD, opt_x: list, opt_y: list) -> None:
    steps = 100
    for _ in range(steps):
        sgd.zero_grad()

        y = f(x)
        opt_y.append(y.item())
        opt_x.append(x.item())

        y.backward()
        sgd.step()


def plot_ravine():
    x = torch.tensor([4.0], requires_grad=True)
    y = torch.tensor([4.0], requires_grad=True)
    sgd_with_momentum_ravine = SGD([x, y], lr=0.03, momentum=0.9)
    opt_x = []
    opt_y = []
    steps = 200
    for _ in range(steps):
        sgd_with_momentum_ravine.zero_grad()

        z = f2(x, y)
        opt_y.append(y.item())
        opt_x.append(x.item())

        z.backward()
        sgd_with_momentum_ravine.step()

    print(f"Momentum SGD on ravine final x: {opt_x[-1]:.4f}, y = {opt_y[-1]:.4f}")
    figure, axis = plt.subplots()
    grid_x, grid_y = torch.meshgrid(
        torch.linspace(-4.5, 4.5, 200), torch.linspace(-4.5, 4.5, 200), indexing="xy"
    )
    grid_z = f2(grid_x, grid_y)
    axis.plot(opt_x, opt_y, marker="o", markersize=1, label="SGD (momentum=0.9)")
    axis.contour(grid_x, grid_y, grid_z, levels=30, cmap="Greys")
    axis.legend()
    axis.set_title("SGD with momentum zig-zagging in a steep, narrow ravine")
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    figure.tight_layout()
    plt.show()
    figure.savefig("results/w06_task04_sgd_with_momentum_ravine.png")


def main() -> int:
    x = torch.tensor([2.0], requires_grad=True)
    sgd = SGD([x], lr=0.02)
    res_x_without_momentum = []
    res_y_without_momentum = []
    train(x, sgd, res_x_without_momentum, res_y_without_momentum)

    print(
        f"Plain SGD final x: {res_x_without_momentum[-1]:.4f}, f(x) = {res_y_without_momentum[-1]:.4f}"
    )

    x_with_momentum = torch.tensor([2.0], requires_grad=True)
    sgd_with_momentum = SGD([x_with_momentum], lr=0.02, momentum=0.9)
    res_x_with_momentum = []
    res_y_with_momentum = []
    train(
        x_with_momentum, sgd_with_momentum, res_x_with_momentum, res_y_with_momentum
    )

    print(
        f"Momentum SGD final x: {res_x_with_momentum[-1]:.4f}, f(x) = {res_y_with_momentum[-1]:.4f}"
    )

    figure, axis = plt.subplots()
    x_val = torch.linspace(-3.0, 2.5, 100)
    y_val = f(x_val)
    axis.plot(x_val, y_val, label="f(x) = x^4 + x^3 - 5x^2")
    axis.plot(
        res_x_without_momentum,
        res_y_without_momentum,
        marker="o",
        markersize=4,
        label="SGD (momentum=0.0)",
    )
    axis.plot(
        res_x_with_momentum,
        res_y_with_momentum,
        marker="o",
        markersize=4,
        label="SGD (momentum=0.9)",
    )

    axis.legend()
    axis.set_title("SGD trajectory with and without momentum")
    axis.set_xlabel("x")
    axis.set_ylabel("f(x)")
    figure.tight_layout()

    plt.show()
    figure.savefig("results/w06_task04_sgd_with_and_without_momentum.png")

    plot_ravine()
    return 0
