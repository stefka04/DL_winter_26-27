import matplotlib.pyplot as plt
import torch

from dl_lib.optim.optimizers import AdamW


def f(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * x**2


def optimize_different_grad_histories(x: torch.Tensor, opt: AdamW) -> list:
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
    x_adamw_large_grad_history = torch.tensor([1.0], requires_grad=True)
    adamw_large_grad_history = AdamW(
        [x_adamw_large_grad_history], lr=0.1, weight_decay=0.03
    )
    adamw_large_grad_history.v[0] = torch.ones_like(adamw_large_grad_history.v[0]) * 10
    opt_x_adamw_large_grad_history = optimize_different_grad_histories(
        x_adamw_large_grad_history, adamw_large_grad_history
    )
    print(
        f"AdamW (large gradient history) final x: {opt_x_adamw_large_grad_history[-1]:.4f}"
    )

    x_adamw_small_grad_history = torch.tensor([1.0], requires_grad=True)
    adamw_small_grad_history = AdamW(
        [x_adamw_small_grad_history], lr=0.1, weight_decay=0.03
    )
    adamw_small_grad_history.v[0] = torch.ones_like(adamw_small_grad_history.v[0]) * 0.1
    opt_x_adamw_small_grad_history = optimize_different_grad_histories(
        x_adamw_small_grad_history, adamw_small_grad_history
    )
    print(
        f"AdamW (small gradient history) final x: {opt_x_adamw_small_grad_history[-1]:.4f}"
    )

    figure, axis = plt.subplots()
    axis.plot(
        list(range(len(opt_x_adamw_large_grad_history))),
        opt_x_adamw_large_grad_history,
        label="AdamW (large gradient history)",
        color="blue",
    )
    axis.plot(
        list(range(len(opt_x_adamw_small_grad_history))),
        opt_x_adamw_small_grad_history,
        label="AdamW (small gradient history)",
        linestyle="dashed",
        color="c",
    )
    axis.legend()
    axis.set_title("AdamW decays both parameters by the same proportion")
    axis.set_xlabel("step")
    axis.set_ylabel("p")
    figure.tight_layout()

    # figure.savefig("results/w06_task09_adamw_same_weight_decay_different_rates.png")
    plt.show()


def main() -> int:
    plotComparisonBetweenGradientHistory()
    return 0
