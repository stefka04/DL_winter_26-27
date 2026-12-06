from typing import cast

from dl_lib.engine.mlp import MLP
from dl_lib.engine.value import Value


def main() -> int:
    mlp = MLP(3, [4, 4, 1])

    x = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
    y_true = [1.0, -1.0, -1.0, 1.0]
    learning_rate = 0.05

    for epoch in range(20):
        y_pred = []
        for x_i in x:
            y_pred.append(cast(Value, mlp(x_i)))
        mse = sum(
            [(y_pred[i] + (-1 * y_true[i])) ** 2 for i in range(len(y_true))],
            start=Value(0.0),
        )
        mse.backward()
        sum_abs_grad = sum([abs(a.grad) for a in mlp.parameters()])
        print(f"{epoch}: loss = {mse}, sum|grad| = {sum_abs_grad}")

        for z in mlp.parameters():
            z.data = z.data - learning_rate * z.grad
            z.grad = 0.0

    return 0
