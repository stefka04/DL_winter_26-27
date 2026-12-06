from typing import cast

from dl_lib.engine.mlp import MLP
from dl_lib.engine.value import Value


def main() -> int:
    mlp = MLP(3, [4, 4, 1])

    x_1 = [2.0, 3.0, -1.0]
    y_pred_1 = cast(Value, mlp(x_1))

    x_2 = [3.0, -1.0, 0.5]
    y_pred_2 = cast(Value, mlp(x_2))

    x_3 = [0.5, 1.0, 1.0]
    y_pred_3 = cast(Value, mlp(x_3))

    x_4 = [1.0, 1.0, -1.0]
    y_pred_4 = cast(Value, mlp(x_4))

    y_pred = [y_pred_1, y_pred_2, y_pred_3, y_pred_4]
    y_true = [1.0, -1.0, -1.0, 1.0]

    mse = sum([(y_pred[i] + (-1 * y_true[i])) ** 2 for i in range(len(y_true))])
    print(f"Predictions: {[y_hat.data for y_hat in y_pred]}")
    print(f"MSE loss: {mse}")

    return 0
