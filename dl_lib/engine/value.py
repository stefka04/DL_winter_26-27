import numpy as np

from dl_lib.activations import functional


class Value:
    def __init__(self, data: float, label: str = ""):
        self.data = data
        self._prev = set()
        self._op = None
        self.label = label
        self.grad = 0.0

    def __repr__(self) -> str:
        return f"Value(data={self.data})"

    def __add__(self, other):
        if not isinstance(other, Value):
            other = Value(other)

        result = Value(self.data + other.data)
        result._prev = {self, other}
        result._op = "+"

        return result

    def __radd__(self, other):
        return self + other

    def __mul__(self, other):
        if not isinstance(other, Value):
            other = Value(other)

        result = Value(self.data * other.data)
        result._prev = {self, other}
        result._op = "*"

        return result

    def __rmul__(self, other):
        return self * other

    def tanh(self):
        tanh_res = functional.tanh(np.array([self.data])).tolist()[0]
        result = Value(tanh_res)
        result._op = "tanh"
        result._prev = {self}

        return result
