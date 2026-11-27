from dl_lib.engine.value import Value


class _OverwritingValue(Value):
    def __add__(self, other):
        if not isinstance(other, _OverwritingValue):
            other = _OverwritingValue(other)

        result = _OverwritingValue(self.data + other.data)
        result._prev = {self, other}
        result._op = "+"

        def _backward():
            self.grad = result.grad
            other.grad = result.grad

        result._backward = _backward

        return result


def main() -> int:
    a = _OverwritingValue(data=3.0)
    b = a + a

    b.backward()

    print(f"{b.data = }")
    print(f"{a.grad = }")

    return 0
