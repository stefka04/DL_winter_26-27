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


class MLP:
    def __init__(self, n_inputs: int, n_outputs: list, rng=None):
        if rng is not None:
            self.rng = rng
        else:
            self.rng = random.Random(42)

        self.layers = []
        self.layers.append(Layer(n_inputs, n_outputs[0], self.rng))
        for i in np.arange(1, len(n_outputs)):
            self.layers.append(Layer(n_outputs[i - 1], n_outputs[i], self.rng))

    def __call__(self, x) -> list | Value:
        prev_output = self.layers[0](x)
        for i in np.arange(1, len(self.layers)):
            prev_output = self.layers[i](prev_output)

        return prev_output if len(prev_output) != 1 else prev_output[0]

    def parameters(self):
        result = []

        for l in self.layers:
            result += l.parameters()

        return result
