from dl_lib.engine.mlp import MLP
from dl_lib.engine.value import Value


def main() -> int:
    x = [Value(2.0), Value(3.0), Value(-1.0)]
    mlp = MLP(3, [4, 4, 1])

    print(f"{mlp(x) = }")
    print(f"Number of layers: {len(mlp.layers)}")

    return 0
