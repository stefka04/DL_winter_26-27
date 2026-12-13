import numpy as np

import dl_lib.activations.functional as activations_func


class SquareNet:
    def __init__(
        self,
        hidden_units: int = 1,
        low: float = -1,
        high: float = 1,
        seed: int | None = None,
    ):
        rng = np.random.default_rng(seed)
        self.hidden_weights = rng.uniform(low, high, size=hidden_units)
        self.hidden_bias = rng.uniform(low, high, size=hidden_units)
        self.output_weights = rng.uniform(low, high, size=hidden_units)
        self.output_bias = rng.uniform(low, high)

    def forward(self, x: np.ndarray):
        if x.ndim == 1:
            x = x.reshape(x.size, 1)

        reshaped_hidden_weights = self.hidden_weights.reshape(
            1, self.hidden_weights.size
        )
        hidden_res = activations_func.sigmoid(
            np.dot(x, reshaped_hidden_weights) + self.hidden_bias
        )
        return np.dot(hidden_res, self.output_weights) + self.output_bias
