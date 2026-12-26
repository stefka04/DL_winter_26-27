import matplotlib.pyplot as plt
import torch

from dl_lib.optim.optimizers import Adam, RMSprop


def optimize(x: torch.Tensor, opt: Adam | RMSprop, withNoise: bool = False) -> list:
    opt_x = []
    steps = 100
    for _ in range(steps):
        opt.zero_grad()

        y = f(x)
        opt_x.append(x.item())

        y.backward()

        if withNoise and x.grad is not None:
            x.grad += torch.randn_like(x.grad)

        opt.step()

    return opt_x


def f(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * x**2


def plotComparisonBetweenOpts() -> None:
    x_rmsprop = torch.tensor([5.0], requires_grad=True)
    rmsprop = RMSprop([x_rmsprop], lr=0.1)
    opt_x_rmsprop = optimize(x_rmsprop, rmsprop, withNoise=True)
    print(f"RMSprop (noisy gradient) final x: {opt_x_rmsprop[-1]:.4f}")

    x_adam = torch.tensor([5.0], requires_grad=True)
    adam = Adam([x_adam], lr=0.1)
    opt_x_adam = optimize(x_adam, adam, withNoise=True)
    print(f"Adam (noisy gradient) final x: {opt_x_adam[-1]:.4f}")

    figure, axis = plt.subplots()
    axis.plot(
        list(range(len(opt_x_rmsprop))),
        opt_x_rmsprop,
        label="RMSprop (noisy gradient)",
    )
    axis.plot(
        list(range(len(opt_x_adam))),
        opt_x_adam,
        label="Adam (noisy gradient)",
    )
    axis.legend()
    axis.set_title("Adam's momentum smooths out noisy gradients where RMSprop jitters")
    axis.set_xlabel("step")
    axis.set_ylabel("x")
    figure.tight_layout()

    # figure.savefig("results/w06_task08_rmsprop_vs_adam_noisy_gradients.png")
    plt.show()


def optimize_different_grad_histories(
    x: torch.Tensor,
    opt: Adam,
) -> list:
    opt_x = []
    steps = 60
    for _ in range(steps):
        opt.zero_grad()

        _ = f(x)
        opt_x.append(x.item())

        # y.backward()
        opt.step()

    return opt_x


def plotComparisonBetweenGradientHistory() -> None:
    x_adam_large_grad_history = torch.tensor([1.0], requires_grad=True)
    adam_large_grad_history = Adam(
        [x_adam_large_grad_history], lr=0.1, weight_decay=0.05
    )
    adam_large_grad_history.v[0] = torch.ones_like(adam_large_grad_history.v[0]) * 10
    opt_x_adam_large_grad_history = optimize_different_grad_histories(
        x_adam_large_grad_history, adam_large_grad_history
    )
    print(
        f"Adam (large gradient history) final x: {opt_x_adam_large_grad_history[-1]:.4f}"
    )

    x_adam_small_grad_history = torch.tensor([1.0], requires_grad=True)
    adam_small_grad_history = Adam(
        [x_adam_small_grad_history], lr=0.1, weight_decay=0.05
    )
    adam_small_grad_history.v[0] = torch.ones_like(adam_small_grad_history.v[0]) * 0.1
    opt_x_adam_small_grad_history = optimize_different_grad_histories(
        x_adam_small_grad_history, adam_small_grad_history
    )
    print(
        f"Adam (small gradient history) final x: {opt_x_adam_small_grad_history[-1]:.4f}"
    )

    figure, axis = plt.subplots()
    axis.plot(
        list(range(len(opt_x_adam_large_grad_history))),
        opt_x_adam_large_grad_history,
        label="Adam (large gradient history)",
    )
    axis.plot(
        list(range(len(opt_x_adam_small_grad_history))),
        opt_x_adam_small_grad_history,
        label="Adam (small gradient history)",
    )
    axis.legend()
    axis.set_title(
        "Adam decays two parameters with the same weight_decay at different rates"
    )
    axis.set_xlabel("step")
    axis.set_ylabel("p")
    figure.tight_layout()

    # figure.savefig("results/w06_task08_adam_same_weight_decay_different_rates.png")
    plt.show()


def main() -> int:
    plotComparisonBetweenOpts()
    plotComparisonBetweenGradientHistory()
    return 0
