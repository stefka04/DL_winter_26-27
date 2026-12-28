import matplotlib.pyplot as plt
import torch

from dl_lib.nn.activations import Tanh
from dl_lib.nn.dropout import Dropout
from dl_lib.nn.module import Module
from dl_lib.nn.sequential import Sequential
from dl_lib.optim.optimizer import Optimizer
from dl_lib.optim.optimizers import SGD


def create_dataset(
    n: int, true_w: torch.Tensor, data_generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.randn(n, 10, generator=data_generator)
    noise = 0.1 * torch.randn(n, 1, generator=data_generator)

    y = x @ true_w + noise

    return (x, y)


def mse(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    return torch.mean((y_pred - y_true) ** 2)


def eval(model: Module, x: torch.Tensor, y_true: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        y_pred = model(x)
        loss = mse(y_true, y_pred)
        return loss.item()


def train(
    model: Module,
    opt: Optimizer,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    epochs: int = 300,
):
    train_losses = [eval(model, x_train, y_train)]
    test_losses = [eval(model, x_test, y_test)]

    for _ in range(epochs):
        model.train()
        opt.zero_grad()

        y_pred = model(x_train)
        loss = mse(y_train, y_pred)
        loss.backward()

        opt.step()

        train_losses.append(eval(model, x_train, y_train))
        test_losses.append(eval(model, x_test, y_test))

    return train_losses, test_losses


class LinearLayer(Module):
    def __init__(self, n_input: int, n_output: int):
        super().__init__()
        self.w = torch.randn(n_input, n_output, requires_grad=True)
        self.b = torch.randn(n_output, requires_grad=True)

    def forward(self, x):
        return x @ self.w + self.b

    def parameters(self):
        return [self.w, self.b]


def main() -> int:
    true_w_generator = torch.Generator().manual_seed(42)
    data_generator = torch.Generator().manual_seed(100)

    true_w = torch.randn(10, 1, generator=true_w_generator)
    x_train, y_train = create_dataset(20, true_w, data_generator)
    x_test, y_test = create_dataset(200, true_w, data_generator)

    torch.manual_seed(42)
    mlp = Sequential(
        LinearLayer(10, 64),
        Tanh(),
        Dropout(),
        LinearLayer(64, 64),
        Tanh(),
        Dropout(),
        LinearLayer(64, 1),
    )
    sgd = SGD(mlp.parameters(), lr=0.01)
    train_losses, test_losses = train(mlp, sgd, x_train, y_train, x_test, y_test)
    print(
        f"With Dropout: train loss = {train_losses[-1]:.4f}, test loss = {test_losses[-1]:.4f} "
    )

    figure, axis = plt.subplots()
    axis.plot(
        list(range(len(train_losses))),
        train_losses,
        label="Train loss, with Dropout",
    )
    axis.plot(
        list(range(len(test_losses))),
        test_losses,
        label="Test loss, with Dropout",
    )
    axis.legend()
    axis.set_title("Dropout narrows the train/test gap from Task 01")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("MSE loss")
    figure.tight_layout()

    # figure.savefig("results/w07_task03_dropout_narrows_gap.png")
    plt.show()

    return 0
