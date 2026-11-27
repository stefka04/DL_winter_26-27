from dl_lib.engine.value import Value


def main() -> int:
    a = Value(data=3.0)
    b = a + a

    b.backward()

    print(f"{b = }")
    print(f"{a.grad = }")

    return 0
