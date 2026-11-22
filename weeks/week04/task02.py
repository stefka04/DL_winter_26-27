from dl_lib.engine.value import Value


def main() -> int:
    a = Value(2.0)
    b = Value(-3.0)
    e = a * b
    c = Value(10.0)
    d = c + e

    print(f"{d = }")
    print(f"{d._op = }")
    print(
        f"d._prev = {[el.data for el in sorted(d._prev, key=lambda el: el.data, reverse=True)]}"
    )
    print(f"{e = }")
    print(f"{e._op = }")
    print(
        f"e._prev{[el.data for el in sorted(e._prev, key=lambda el: el.data, reverse=True)]}"
    )

    return 0
