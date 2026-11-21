from dl_lib.engine.value import Value


def main() -> int:
    a = Value(2.0)
    b = Value(-3.0)
    c = Value(10.0)

    print(f"{a = }")
    print(f"{b = }")
    print(f"{c = }")
    print(f"{(a + b) = }")
    print(f"{(a * b) = }")
    print(f"{(a * b + c) = }")
    
    return 0
