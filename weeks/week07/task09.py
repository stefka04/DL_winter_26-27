import torch

from dl_lib.nn.activations import Tanh
from dl_lib.nn.dropout import Dropout
from dl_lib.nn.module import Module
from dl_lib.nn.normalization import BatchNorm1d, LayerNorm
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


def create_models():
    return [
        (
            "plain MLP",
            Sequential(
                LinearLayer(10, 64),
                Tanh(),
                LinearLayer(64, 64),
                Tanh(),
                LinearLayer(64, 1),
            ),
            "no regularization, overfits the 20-example train set",
        ),
        (
            "+Dropout",
            Sequential(
                LinearLayer(10, 64),
                Tanh(),
                Dropout(),
                LinearLayer(64, 64),
                Tanh(),
                Dropout(),
                LinearLayer(64, 1),
            ),
            "randomly zeroes activations, narrows the train/test gap",
        ),
        (
            "+BatchNorm1d",
            Sequential(
                LinearLayer(10, 64),
                BatchNorm1d(64),
                Tanh(),
                LinearLayer(64, 64),
                BatchNorm1d(64),
                Tanh(),
                LinearLayer(64, 1),
            ),
            "normalizes over the batch, mainly a training stabilizer here",
        ),
        (
            "+LayerNorm",
            Sequential(
                LinearLayer(10, 64),
                LayerNorm(64),
                Tanh(),
                LinearLayer(64, 64),
                LayerNorm(64),
                Tanh(),
                LinearLayer(64, 1),
            ),
            "normalizes per sample, stable even with this tiny batch",
        ),
    ]


def calculate_r2_score(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    ss_res = torch.sum((y_true - y_pred) ** 2)
    ss_tot = torch.sum((y_true - y_true.mean()) ** 2)

    return (1 - ss_res / ss_tot).item()


def main() -> int:
    true_w_generator = torch.Generator().manual_seed(42)
    data_generator = torch.Generator().manual_seed(100)

    true_w = torch.randn(10, 1, generator=true_w_generator)
    x_train, y_train = create_dataset(
        50, true_w, data_generator
    )  # increase train data size
    x_test, y_test = create_dataset(200, true_w, data_generator)
    torch.manual_seed(42)
    y_pred_baseline = y_train.mean()
    baseline_r2 = calculate_r2_score(y_test, y_pred_baseline)
    results = [
        (
            "baseline",
            baseline_r2,
            "mean predictor, ignores x",
        )
    ]
    models = create_models()
    print(f"{'model':<15}{'test r2':<12}comment")
    print(f"{results[0][0]:<15}{results[0][1]:<12.4f}{results[0][2]}")

    for model_name, model, comment in models:
        sgd = SGD(model.parameters(), lr=0.05)  # increase lr
        train(
            model, sgd, x_train, y_train, x_test, y_test, epochs=1000
        )  # increase epochs
        r2_score = calculate_r2_score(y_test, model(x_test))
        results.append((model_name, r2_score, comment))
        print(f"{model_name:<15}{r2_score:<12.4f}{comment}")

    best_model_name = "baseline"
    best_model_r2 = baseline_r2

    for model_name, test_r2, _ in results:
        if test_r2 > best_model_r2:
            best_model_name = model_name
            best_model_r2 = test_r2

    print(f"Best model: {best_model_name} (test r2 = {best_model_r2:.4f})")
    return 0
