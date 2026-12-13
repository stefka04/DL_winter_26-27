import numpy as np

from dl_lib.activations import functional as activations_func
from dl_lib.losses import functional as losses_functional
from dl_lib.perceptron import functional as perceptron_functional
from dl_lib.perceptron.square_net import SquareNet


def dataset_loss(
    x: np.ndarray,
    y_true: np.ndarray,
    model: SquareNet,
    loss=losses_functional.mse,
    hidden_weights: np.ndarray | None = None,
    hidden_bias: np.ndarray | None = None,
    output_weights: np.ndarray | None = None,
    output_bias: np.ndarray | None = None,
) -> float:
    h_w = model.hidden_weights if hidden_weights is None else hidden_weights
    h_b = model.hidden_bias if hidden_bias is None else hidden_bias
    o_w = model.output_weights if output_weights is None else output_weights
    o_b = model.output_bias if output_bias is None else output_bias

    if x.ndim == 1:
        x = x.reshape(x.size, 1)

    reshaped_hidden_weights = h_w.reshape(1, h_w.size)
    hidden_res = activations_func.sigmoid(np.dot(x, reshaped_hidden_weights) + h_b)
    y_pred = np.dot(hidden_res, o_w) + o_b

    return loss(y_true, y_pred)


def train(
    model: SquareNet,
    dataset: list,
    learning_rate: float,
    epochs: int,
    loss=losses_functional.mse,
    log_every: int = 1,
) -> list:
    x = np.array([tup[0] for tup in dataset])
    y_true = np.array([tup[1] for tup in dataset])
    result = []

    for epoch in np.arange(1, epochs + 1):
        grad_hidden_weights = perceptron_functional.numerical_gradient(
            lambda w: dataset_loss(x, y_true, model, loss, hidden_weights=w),
            model.hidden_weights,
        )

        grad_hidden_bias = perceptron_functional.numerical_gradient(
            lambda b: dataset_loss(x, y_true, model, loss, hidden_bias=b),
            model.hidden_bias,
        )
        grad_output_weights = perceptron_functional.numerical_gradient(
            lambda w: dataset_loss(x, y_true, model, loss, output_weights=w),
            model.output_weights,
        )
        grad_output_bias = perceptron_functional.numerical_gradient(
            lambda b: dataset_loss(x, y_true, model, loss, output_bias=b),
            np.array([model.output_bias]),
        )

        model.hidden_weights = perceptron_functional.gradient_descent_step(
            model.hidden_weights, grad_hidden_weights, learning_rate
        )
        model.hidden_bias = perceptron_functional.gradient_descent_step(
            model.hidden_bias, grad_hidden_bias, learning_rate
        )
        model.output_weights = perceptron_functional.gradient_descent_step(
            model.output_weights, grad_output_weights, learning_rate
        )
        model.output_bias = perceptron_functional.gradient_descent_step(
            model.output_bias, grad_output_bias, learning_rate
        )[0]

        if epoch % log_every == 0 or epoch == epochs:
            current_loss = loss(y_true, model.forward(x))
            result.append((epoch, current_loss))
    return result


def main() -> int:
    epochs = 80000
    square_dataset = [(x, x**2) for x in np.arange(-8, 9)]
    square_net_model = SquareNet(hidden_units=12, low=-1.0, high=1.0, seed=42)

    print("Training")
    train_result_with_seed = train(
        square_net_model,
        square_dataset,
        learning_rate=0.01,
        epochs=epochs,
        loss=losses_functional.mse,
        log_every=10000,
    )

    for epoch, loss in train_result_with_seed:
        print(f"  epoch {epoch}: loss={loss:.6f}")

    x = np.array([tup[0] for tup in square_dataset])
    y_true = np.array([tup[1] for tup in square_dataset])

    print("Predictions")
    predictions = square_net_model.forward(x)
    for i in np.arange(len(x)):
        print(f"  model({x[i]}) = {predictions[i]:.6f} (x^2 = {y_true[i]})")

    return 0
