import numpy as np

import dl_lib.activations.functional as func


class Xor:
    def __init__(self, low: float = -1.0, high: float = 1.0, seed: int | None = None):
        rng = np.random.default_rng(seed)
        self.hidden_weights = rng.uniform(low, high, size=4).reshape(2, 2)
        self.hidden_bias = rng.uniform(low, high, size=2)
        self.output_weights = rng.uniform(low, high, size=2)
        self.output_bias = rng.uniform(low, high)

    def forward(self, x: np.ndarray) -> np.ndarray:
        hidden_res = func.sigmoid(np.dot(x, self.hidden_weights) + self.hidden_bias)
        output_res = func.sigmoid(
            np.dot(hidden_res, self.output_weights) + self.output_bias
        )
        return output_res


def forward(model: Xor, x1: float, x2: float) -> np.ndarray:
    return model.forward(np.array([x1, x2]))
