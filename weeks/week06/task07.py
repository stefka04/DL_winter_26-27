import matplotlib.pyplot as plt
import torch

from dl_lib.optim.optimizers import AdaGrad, RMSprop


def plotComparisonBetweenOpts() -> None:
    x_adagrad_with_spike = torch.tensor([5.0], requires_grad=True)
    adagrad_with_spike = AdaGrad([x_adagrad_with_spike], lr=0.5)
    opt_x_adagrad_with_spike = optimize(
        x_adagrad_with_spike, adagrad_with_spike, withSpike=True
    )
    print(f"Adagrad (early spike) final x: {opt_x_adagrad_with_spike[-1]:.4f}")

    x_rmsprop_with_spike = torch.tensor([5.0], requires_grad=True)
    rmsprop_with_spike = RMSprop([x_rmsprop_with_spike], lr=0.5)
    opt_x_rmsprop_with_spike = optimize(
        x_rmsprop_with_spike, rmsprop_with_spike, withSpike=True
    )
    print(f"RMSprop (early spike) final x: {opt_x_rmsprop_with_spike[-1]:.4f}")

    figure, axis = plt.subplots()
    axis.plot(
        list(range(len(opt_x_adagrad_with_spike))),
        opt_x_adagrad_with_spike,
        label="Adagrad (one early gradient spike)",
    )
    axis.plot(
        list(range(len(opt_x_rmsprop_with_spike))),
        opt_x_rmsprop_with_spike,
        label="RMSprop (early spike)",
    )
    axis.legend()
    axis.set_title("RMSprop recovers from an early gradient spike when AdaGrad stalls")
    axis.set_xlabel("step")
    axis.set_ylabel("x")
    figure.tight_layout()

    # figure.savefig("results/w06_task07_rmsprop_vs_adagrad_with_spike.png")
    plt.show()


def optimize(
    x: torch.Tensor,
    opt: AdaGrad | RMSprop,
    withSpike: bool = False,
    withNoise: bool = False,
    steps: int = 150,
) -> list:
    opt_x = []
    for i in range(steps):
        opt.zero_grad()

        y = f(x)
        opt_x.append(x.item())

        y.backward()

        if withSpike and i == 0 and x.grad is not None:
            x.grad *= 100

        if withNoise and x.grad is not None:
            x.grad += torch.randn_like(x.grad)

        opt.step()

    return opt_x


def f(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * x**2


def plotComparisonBetweenNoisyGradients() -> None:
    x = torch.tensor([5.0], requires_grad=True)
    rmsprop = RMSprop([x], lr=0.1)
    opt_x = optimize(x, rmsprop, steps=100)
    print(f"RMSprop (clean gradient) final x: {opt_x[-1]:.4f}")

    x_with_noise = torch.tensor([5.0], requires_grad=True)
    rmsprop_with_noise = RMSprop([x_with_noise], lr=0.1)
    opt_x_with_noise = optimize(
        x_with_noise, rmsprop_with_noise, withNoise=True, steps=100
    )
    print(f"RMSprop (noisy gradient) final x: {opt_x_with_noise[-1]:.4f}")

    figure, axis = plt.subplots()
    axis.plot(
        list(range(len(opt_x))),
        opt_x,
        label="RMSprop (clean gradient)",
    )
    axis.plot(
        list(range(len(opt_x_with_noise))),
        opt_x_with_noise,
        label="RMSprop (noisy gradient)",
    )
    axis.legend()
    axis.set_title("RMSprop jitters around the minimum under noisy gradients")
    axis.set_xlabel("step")
    axis.set_ylabel("x")
    figure.tight_layout()

    # figure.savefig("results/w06_task07_rmsprop_jitters_under_noisy_gradients.png")
    plt.show()


def main() -> int:
    plotComparisonBetweenOpts()
    plotComparisonBetweenNoisyGradients()
    return 0
