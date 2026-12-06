import random

import numpy as np

from dl_lib.engine.value import Value


class Neuron:
    def __init__(self, n_inputs: int, rng=None):
        if rng is not None:
            self.rng = rng
        else:
            self.rng = random.Random(42)
        self.w = np.zeros(n_inputs, dtype=object)
        for i in np.arange(n_inputs):
            self.w[i] = Value(self.rng.uniform(-1, 1))
        self.b = Value(self.rng.uniform(-1, 1))

    def __call__(self, x: list) -> Value:
        z = Value(self.b.data)
        for i in np.arange(len(x)):
            z += x[i] * self.w[i]

        return z.tanh()

    def parameters(self) -> list:
        return list(self.w) + [self.b]
