import matplotlib.pyplot as plt
import torch

from dl_lib.optim.optimizers import SGD, AdaGrad


def plotComparisonBetweenOpts():
    x_sgd_ravine = torch.tensor([4.0], requires_grad=True)
    y_sgd_ravine = torch.tensor([4.0], requires_grad=True)
    sgd_with_momentum_ravine = SGD([x_sgd_ravine, y_sgd_ravine], lr=0.1, momentum=0.9)
    opt_x_sgd, opt_y_sgd = optimize_ravine(
        x_sgd_ravine, y_sgd_ravine, sgd_with_momentum_ravine
    )
    print(f"SGD (momentum) final: {opt_x_sgd[-1]:.4f}, y = {opt_y_sgd[-1]:.4f}")

    x_adagrad_ravine = torch.tensor([4.0], requires_grad=True)
    y_adagrad_ravine = torch.tensor([4.0], requires_grad=True)
    adagrad_ravine = AdaGrad([x_adagrad_ravine, y_adagrad_ravine], lr=0.8)
    opt_x_adagrad, opt_y_adagrad = optimize_ravine(
        x_adagrad_ravine, y_adagrad_ravine, adagrad_ravine
    )
    print(f"Adagrad final final: x={opt_x_adagrad[-1]:.4f}, y={opt_y_adagrad[-1]:.4f}")

    figure, axis = plt.subplots()
    grid_x, grid_y = torch.meshgrid(
        torch.linspace(-4.5, 4.5, 200), torch.linspace(-4.5, 4.5, 200), indexing="xy"
    )
    grid_z = f_ravine(grid_x, grid_y)
    axis.plot(
        opt_x_sgd, opt_y_sgd, marker="o", markersize=2, label="SGD (momentum=0.9)"
    )
    axis.plot(opt_x_adagrad, opt_y_adagrad, marker="o", markersize=2, label="AdaGrad")
    axis.contour(grid_x, grid_y, grid_z, levels=30, cmap="Greys")
    axis.legend()
    axis.set_title("AdaGrad vs. SGD with momentum on an elongated ravine")
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    figure.tight_layout()
    plt.show()
    figure.savefig("results/w06_task06_sgd_with_momentum_vs_adagrad_ravine.png")


def optimize_ravine(x: torch.Tensor, y: torch.Tensor, opt: SGD | AdaGrad) -> tuple:
    opt_x = []
    opt_y = []
    steps = 100
    for _ in range(steps):
        opt.zero_grad()

        z = f_ravine(x, y)
        opt_y.append(y.item())
        opt_x.append(x.item())

        z.backward()
        opt.step()

    return (opt_x, opt_y)


def f_ravine(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return 10 * x**2 + 0.1 * y**2


def plotAdagradSpike() -> None:
    x_adagrad_no_spike = torch.tensor([5.0], requires_grad=True)
    adagrad_no_spike = AdaGrad([x_adagrad_no_spike], lr=0.8)
    opt_x_adagrad_no_spike = optimize(x_adagrad_no_spike, adagrad_no_spike)
    print(f"Adagrad (no spike) final: {opt_x_adagrad_no_spike[-1]:.4f}")

    x_adagrad_with_spike = torch.tensor([5.0], requires_grad=True)
    adagrad_with_spike = AdaGrad([x_adagrad_with_spike], lr=0.8)
    opt_x_adagrad_with_spike = optimize(
        x_adagrad_with_spike, adagrad_with_spike, withSpike=True
    )
    print(f"Adagrad (early spike) final: {opt_x_adagrad_with_spike[-1]:.4f}")

    figure, axis = plt.subplots()
    axis.plot(
        list(range(len(opt_x_adagrad_no_spike))),
        opt_x_adagrad_no_spike,
        label="Adagrad (no spike)",
    )
    axis.plot(
        list(range(len(opt_x_adagrad_with_spike))),
        opt_x_adagrad_with_spike,
        label="Adagrad (one early gradient spike)",
    )
    axis.legend()
    axis.set_title("AdaGrad stalls after one unusually large early gradient")
    axis.set_xlabel("step")
    axis.set_ylabel("x")
    figure.tight_layout()

    plt.show()
    figure.savefig("results/w06_task06_adagrad_stalls_after_large_early_grad.png")


def optimize(x: torch.Tensor, opt: AdaGrad, withSpike: bool = False) -> list:
    opt_x = []
    steps = 150
    for i in range(steps):
        opt.zero_grad()

        y = f(x)
        opt_x.append(x.item())

        y.backward()

        if withSpike and i == 0 and x.grad is not None:
            x.grad *= 100

        opt.step()

    return opt_x


def f(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * x**2


def main() -> int:
    plotComparisonBetweenOpts()
    plotAdagradSpike()

    return 0
