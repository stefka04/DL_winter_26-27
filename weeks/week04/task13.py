from dl_lib.engine.value import Value


def main() -> int:
    a = Value(data=2.0)
   
    print(f"{a + 1.0 = }")
    print(f"{1.0 + a = }")
    print(f"{a * 2.0 = }")
    print(f"{2.0 * a = }")
    print(f"{a ** 2.0 = }")
    print(f"{a / 2.0 = }")
    print(f"{a.exp() = }")
    
    return 0
