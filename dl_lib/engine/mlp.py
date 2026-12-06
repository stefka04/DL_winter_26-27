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
        z = self.b
        for i in np.arange(len(x)):
            z += x[i] * self.w[i]

        return z.tanh()

    def parameters(self) -> list:
        return list(self.w) + [self.b]


class Layer:
    def __init__(self, n_inputs: int, n_outputs: int, rng=None):
        if rng is not None:
            self.rng = rng
        else:
            self.rng = random.Random(42)
        self.neurons = [Neuron(n_inputs, self.rng) for i in np.arange(n_outputs)]

    def __call__(self, x: list) -> list:
        return [n(x) for n in self.neurons]

    def parameters(self) -> list:
        result = []

        for n in self.neurons:
            result += n.parameters()

        return result
