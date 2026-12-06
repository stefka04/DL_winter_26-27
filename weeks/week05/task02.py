from dl_lib.engine.mlp import Neuron
from dl_lib.engine.value import Value


def main() -> int:
    x = [Value(2.0), Value(3.0), Value(-1.0)]
    neuron = Neuron(len(x))

    print(f"neuron.w = {[w.data for w in neuron.w]}")
    print(f"neuron.b = {neuron.b.data}")
    print(f"{neuron(x) = }")

    return 0
