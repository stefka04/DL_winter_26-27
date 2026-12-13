import numpy as np

from dl_lib.activations import functional as activations_func
from dl_lib.losses import functional as losses_functional
from dl_lib.perceptron import datasets
from dl_lib.perceptron import functional as perceptron_functional
from dl_lib.perceptron.xor import Xor


def dataset_loss_xor(
    x: np.ndarray,
    y_true: np.ndarray,
    model: Xor,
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

    hidden_res = activations_func.sigmoid(np.dot(x, h_w) + h_b)
    y_pred = activations_func.sigmoid(np.dot(hidden_res, o_w) + o_b)

    return loss(y_true, y_pred)


def train(
    model: Xor,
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
            lambda w: dataset_loss_xor(x, y_true, model, loss, hidden_weights=w),
            model.hidden_weights,
        )
        model.hidden_weights = perceptron_functional.gradient_descent_step(
            model.hidden_weights, grad_hidden_weights, learning_rate
        )

        grad_hidden_bias = perceptron_functional.numerical_gradient(
            lambda b: dataset_loss_xor(x, y_true, model, loss, hidden_bias=b),
            model.hidden_bias,
        )
        model.hidden_bias = perceptron_functional.gradient_descent_step(
            model.hidden_bias, grad_hidden_bias, learning_rate
        )

        grad_output_weights = perceptron_functional.numerical_gradient(
            lambda w: dataset_loss_xor(x, y_true, model, loss, output_weights=w),
            model.output_weights,
        )
        model.output_weights = perceptron_functional.gradient_descent_step(
            model.output_weights, grad_output_weights, learning_rate
        )

        grad_output_bias = perceptron_functional.numerical_gradient(
            lambda b: dataset_loss_xor(x, y_true, model, loss, output_bias=b),
            np.array([model.output_bias]),
        )
        model.output_bias = perceptron_functional.gradient_descent_step(
            model.output_bias, grad_output_bias, learning_rate
        )[0]

        if epoch % log_every == 0 or epoch == epochs:
            current_loss = loss(y_true, model.forward(x))
            result.append((epoch, current_loss))
    return result


def main() -> int:
    epochs = 10000
    xor_dataset = datasets.xor_dataset()
    xor_model_with_seed = Xor(low=-1.0, high=1.0, seed=42)

    print("First attempt - seed=42")
    train_result_with_seed = train(
        xor_model_with_seed,
        xor_dataset,
        learning_rate=0.1,
        epochs=epochs,
        loss=losses_functional.binary_cross_entropy,
        log_every=2000,
    )

    for epoch, loss in train_result_with_seed:
        print(f"  epoch {epoch}: loss={loss:.6f}")

    x = np.array([tup[0] for tup in xor_dataset])
    y_true = np.array([tup[1] for tup in xor_dataset])

    predictions = xor_model_with_seed.forward(x)
    for i in np.arange(y_true.size):
        print(
            f"  XOR ({x[i][0]}, {x[i][1]}) = {y_true[i]} -> predicted {predictions[i]:.6f}"
        )

    print("Second attempt - seed=1 (a different random start)")
    xor_model_with_different_seed = Xor(low=-1.0, high=1.0, seed=1)
    train_result_with_different_seed = train(
        xor_model_with_different_seed,
        xor_dataset,
        learning_rate=0.1,
        epochs=epochs,
        loss=losses_functional.binary_cross_entropy,
        log_every=2000,
    )

    for epoch, loss in train_result_with_different_seed:
        print(f"  epoch {epoch}: loss={loss:.6f}")

    predictions = xor_model_with_different_seed.forward(x)
    for i in np.arange(y_true.size):
        print(
            f"  XOR ({x[i][0]}, {x[i][1]}) = {y_true[i]} -> predicted {predictions[i]:.6f}"
        )

    return 0
