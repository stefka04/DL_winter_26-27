import matplotlib.pyplot as plt
import torch

from dl_lib.nn.activations import Tanh
from dl_lib.nn.module import Module
from dl_lib.nn.normalization import BatchNorm1d
from dl_lib.nn.sequential import Sequential
from dl_lib.optim.optimizer import Optimizer
from dl_lib.optim.optimizers import SGD


def create_dataset(
    n: int, true_w: torch.Tensor, data_generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.randn(n, 10, generator=data_generator)

    y = x @ true_w

    return (x, y)


def mse(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    return torch.mean((y_pred - y_true) ** 2)


def eval(model: Module, x: torch.Tensor, y_true: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        y_pred = model(x)
        loss = mse(y_true, y_pred)
        return loss.item()


def calculate_average_gradients(model: Sequential) -> list:
    average_w_grads = []
    for layer in model.modules:
        if not isinstance(layer, LinearLayer):
            continue
        if layer.w.grad is not None:
            average_w_grads.append(layer.w.grad.abs().mean().item())
        else:
            average_w_grads.append(0)

    return average_w_grads


def train(
    model: Sequential,
    opt: Optimizer,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    epochs: int = 50,
) -> tuple:
    train_losses = []
    gradients = []
    for _ in range(epochs):
        model.train()
        opt.zero_grad()

        y_pred = model(x_train)
        loss = mse(y_train, y_pred)
        loss.backward()

        train_losses.append(eval(model, x_train, y_train))
        gradients.append(calculate_average_gradients(model))

        opt.step()

    return (train_losses, gradients)


class LinearLayer(Module):
    def __init__(self, n_input: int, n_output: int):
        super().__init__()
        self.w = (torch.randn(n_input, n_output) * 0.1).requires_grad_()
        self.b = torch.zeros(n_output, requires_grad=True)

    def forward(self, x):
        return x @ self.w + self.b

    def parameters(self):
        return [self.w, self.b]


def print_first_subtask():
    x = torch.Tensor([[1, 10, 1.5], [1, 18, -5.2], [5, 10, 6.1], [5, 18, -1.3]])
    batch_norm = BatchNorm1d(3)
    batch_norm.eval()
    w = torch.rand(3)
    y = w * x
    print(f"gamma = {batch_norm.gamma}")
    print(f"beta = {batch_norm.beta}")
    print(f"{x.mean(dim=0) = }")
    print(f"{x.var(dim=0, unbiased=False) = }")
    print(f"{batch_norm(x).mean(dim=0) = }")
    print(f"{batch_norm(x).var(dim=0, unbiased=False) = }")
    print(
        f"Before any forward call: running_mean = {batch_norm.running_mean}, running_var = {batch_norm.running_var}"
    )

    opt = SGD(batch_norm.parameters(), 0.01)
    batch_norm.train()
    print(f"{batch_norm(x).mean(dim=0) = }")
    print(f"{batch_norm(x).var(dim=0, unbiased=False) = }")
    opt.zero_grad()

    y_pred = batch_norm(x)
    loss = mse(y, y_pred)

    loss.backward()
    opt.step()
    batch_norm.eval()

    print(
        f"After one training call: running_mean = {batch_norm.running_mean}, running_var = {batch_norm.running_var}"
    )
    print(f"Evaluating: {batch_norm(x).mean(dim=0) = }")


def main() -> int:
    print_first_subtask()
    true_w_generator = torch.Generator().manual_seed(42)
    data_generator = torch.Generator().manual_seed(100)

    true_w = torch.randn(10, 1, generator=true_w_generator)
    x_train, y_train = create_dataset(128, true_w, data_generator)

    torch.manual_seed(42)
    mlp = Sequential(LinearLayer(10, 32), BatchNorm1d(32), Tanh())
    for _ in range(11):
        mlp.append(LinearLayer(32, 32))
        mlp.append(BatchNorm1d(32))
        mlp.append(Tanh())
    mlp.append(LinearLayer(32, 1))

    sgd = SGD(mlp.parameters(), lr=0.01)
    train_losses, average_gradients = train(mlp, sgd, x_train, y_train)
    print(
        f"Without BatchNorm1d: loss[0] = {train_losses[0]:.4f}, loss[25] = {train_losses[25]:.4f}, loss[-1] = {train_losses[-1]:.4f}"
    )
    print(
        f"Without BatchNorm1d: gradient magnitude per layer = {average_gradients[-1]}"
    )

    figure, axis = plt.subplots()
    axis.semilogy(
        list(range(1, len(average_gradients[-1]) + 1)),
        average_gradients[-1],
        marker="o",
    )
    axis.set_title("BatchNorm1 recovers gradient flow across all 12 layers")
    axis.set_xlabel("Layer (1 = first, 12 = last)")
    axis.set_ylabel("Mean |gradient| (log scale)")
    figure.tight_layout()

    # figure.savefig("results/w07_task05_batchnorm_recovers_gradients.png")
    plt.show()

    return 0
