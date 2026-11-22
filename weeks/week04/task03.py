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

    nodes, edges = graph.trace(d)
    print(f"Number of nodes: {len(nodes)}")
    print(f"Number of edges: {len(edges)}")

    dot = graph.draw_dot(d)
    # svg_bytes = dot.pipe(format="svg")
    # print(type(svg_bytes).__name__)
    # print(svg_bytes[:15])

    # dot.render("w4_t3_computation_graph", format="svg", view=True)
    return 0
