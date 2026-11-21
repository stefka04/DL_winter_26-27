class Value:
    def __init__(self, data: float):
        self.data = data
        self._prev = set()
        self._op = None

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
