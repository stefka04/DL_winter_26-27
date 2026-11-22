from dl_lib.engine import graph
from dl_lib.engine.value import Value


def main() -> int:
    a = Value(2.0, label="a")
    b = Value(-3.0, label="b")
    c = Value(10.0, label="c")
    e = a * b
    e.label = "e"
    d = c + e
    d.label = "d"
    f = Value(5.0, label="f")
    output = d * f
    output.label = "output"

    print(f"{output = }")
    print(f"{output.grad = }")
    print(f"{d.grad = }")

    dot = graph.draw_dot(output)

    # dot.render("w4_t4_computation_graph", format="svg", view=True)
    return 0
