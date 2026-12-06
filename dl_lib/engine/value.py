import numpy as np

from dl_lib.activations import functional


class Value:
    def __init__(self, data: float, label: str = ""):
        self.data = data
        self._prev = set()
        self._op = None
        self.label = label
        self.grad = 0.0
        self._backward = lambda: None

    def __repr__(self) -> str:
        return f"Value(data={self.data})"

    def __add__(self, other):
        if not isinstance(other, Value):
            other = Value(other)

        result = Value(self.data + other.data)
        result._prev = {self, other}
        result._op = "+"

        def _backward():
            self.grad += result.grad
            other.grad += result.grad

        result._backward = _backward

        return result

    def __radd__(self, other):
        return self + other

    def __mul__(self, other):
        if not isinstance(other, Value):
            other = Value(other)

        result = Value(self.data * other.data)
        result._prev = {self, other}
        result._op = "*"

        def _backward():
            self.grad += other.data * result.grad
            other.grad += self.data * result.grad

        result._backward = _backward

        return result

    def __rmul__(self, other):
        return self * other

    def __pow__(self, power):
        result = Value(self.data**power)
        result._prev = {self}
        result._op = "**"

        def _backward():
            self.grad += result.grad * power * (self.data ** (power - 1))

        result._backward = _backward

        return result

    def __truediv__(self, other):
        if not isinstance(other, Value):
            other = Value(other)

        result = Value(self.data / other.data)
        result._prev = {self, other}
        result._op = "/"

        def _backward():
            self.grad += result.grad * (1 / other.data)
            other.grad += result.grad * self.data * (-1 / (other.data**2))

        result._backward = _backward

        return result

    def exp(self):
        result = Value(np.exp(self.data))
        result._prev = {self}
        result._op = "exp"

        def _backward():
            self.grad += result.grad * np.exp(self.data)

        result._backward = _backward

        return result

    def tanh(self):
        tanh_res = functional.tanh(np.array([self.data])).tolist()[0]
        result = Value(tanh_res)
        result._op = "tanh"
        result._prev = {self}

        def _backward():
            self.grad += result.grad * (1 - result.data**2)

        result._backward = _backward

        return result

    def backward(self):
        self.grad = 1.0
        from dl_lib.engine.graph import top_sort

        top_sort_order = top_sort(self)
        reversed_top_sort_order = top_sort_order[::-1]

        for node in reversed_top_sort_order:
            node._backward()
