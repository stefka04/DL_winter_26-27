from dl_lib.engine.mlp import Layer
from dl_lib.engine.value import Value


def main() -> int:
    x = [Value(2.0), Value(3.0), Value(-1.0)]
    layer = Layer(len(x), 4)

    print(f"layer(x) = {[output.data for output in layer(x)]}")
    print(f"Number of neurons: {len(layer.neurons)}")

    return 0
