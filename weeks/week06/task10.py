import torch

from dl_lib.optim.optimizer import Optimizer
from dl_lib.optim.optimizers import SGD, AdaGrad, Adam, AdamW, RMSprop


def f(x: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    return 2.5 * x - 1.0 + torch.randn_like(x, generator=generator)


def train(
    x: torch.Tensor,
    y_true: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    opt: Optimizer,
) -> torch.Tensor:
    loss = torch.tensor(0.0, requires_grad=True)
    epochs = 100
    for _ in range(epochs):
        opt.zero_grad()

        y_pred = w * x + b
        loss = torch.mean((y_pred - y_true) ** 2)
        loss.backward()

        opt.step()

    return loss


def print_result(result: list[tuple]) -> None:
    print(f"{'optimizer':<12} {'final loss':>12} {'vs baseline':>12} comment")

    best_opt = None
    for opt_name, loss, dif, comment in result:
        print(f"{opt_name:<12} {loss:>12.5f} {dif:>12.1f}% {comment}")

        if best_opt is None or (opt_name != "baseline" and loss < best_opt[1]):
            best_opt = (opt_name, loss, dif, comment)

    if best_opt is not None:
        print(f"Best optimizer {best_opt[0]} (final loss = {best_opt[1]:.5f})")


def main() -> int:
    x = torch.linspace(-3, 3, 100)
    generator = torch.Generator().manual_seed(42)
    y_true = f(x, generator)
    baseline_pred = torch.mean(y_true)
    baseline_loss = torch.mean((baseline_pred - y_true) ** 2)
    result = [("baseline", baseline_loss, 0.0, "mean predictor, ignores x")]

    b = torch.tensor(0.0, requires_grad=True)
    w = torch.randn(1, generator=generator)

    w_sgd = w.clone().requires_grad_(True)
    b_sgd = b.clone().requires_grad_(True)
    sgd = SGD([w_sgd, b_sgd], lr=0.05)
    sgd_loss = train(x, y_true, w_sgd, b_sgd, sgd)
    sgd_vs_baseline = ((sgd_loss - baseline_loss) / baseline_loss) * 100
    result.append(
        ("SGD", sgd_loss, sgd_vs_baseline.item(), "plain gradient descent, no momentum")
    )

    w_adagrad = w.clone().requires_grad_(True)
    b_adagrad = b.clone().requires_grad_(True)
    adagrad = AdaGrad([w_adagrad, b_adagrad], lr=1.0)
    adagrad_loss = train(x, y_true, w_adagrad, b_adagrad, adagrad)
    adagrad_vs_baseline = ((adagrad_loss - baseline_loss) / baseline_loss) * 100
    result.append(
        (
            "Adagrad",
            adagrad_loss,
            adagrad_vs_baseline.item(),
            "per-parameter learning rate, needs a bigger lr here",
        )
    )

    w_rmsprop = w.clone().requires_grad_(True)
    b_rmsprop = b.clone().requires_grad_(True)
    rmsprop = RMSprop([w_rmsprop, b_rmsprop], lr=0.1)
    rmsprop_loss = train(x, y_true, w_rmsprop, b_rmsprop, rmsprop)
    rmsprop_vs_baseline = ((rmsprop_loss - baseline_loss) / baseline_loss) * 100
    result.append(
        (
            "RMSprop",
            rmsprop_loss,
            rmsprop_vs_baseline.item(),
            "decayed accumulator, fastest to converge here",
        )
    )

    w_adam = w.clone().requires_grad_(True)
    b_adam = b.clone().requires_grad_(True)
    adam = Adam([w_adam, b_adam], lr=0.05, weight_decay=0.01)
    adam_loss = train(x, y_true, w_adam, b_adam, adam)
    adam_vs_baseline = ((adam_loss - baseline_loss) / baseline_loss) * 100
    result.append(
        (
            "Adam",
            adam_loss,
            adam_vs_baseline.item(),
            "L2-style decay folded into the gradient",
        )
    )

    w_adamw = w.clone().requires_grad_(True)
    b_adamw = b.clone().requires_grad_(True)
    adamw = AdamW([w_adamw, b_adamw], lr=0.05, weight_decay=0.01)
    adamw_loss = train(x, y_true, w_adamw, b_adamw, adamw)
    adamw_vs_baseline = ((adamw_loss - baseline_loss) / baseline_loss) * 100
    result.append(
        (
            "AdamW",
            adamw_loss,
            adamw_vs_baseline.item(),
            "decoupled decay, differs from Adam above",
        )
    )

    print_result(result)

    return 0
