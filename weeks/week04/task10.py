from dl_lib.engine.value import Value


def main() -> int:
    a = Value(2.0, label="a")
    b = Value(-3.0, label="b")
    c = a + b

    c.backward()

    print(f"{c = }")
    print(f"{a.grad = }")
    print(f"{b.grad = }")

    return 0
