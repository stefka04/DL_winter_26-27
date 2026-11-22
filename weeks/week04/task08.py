from dl_lib.engine import graph
from dl_lib.engine.value import Value


def main() -> int:
    x1 = Value(2.0, label="x1")
    w1 = Value(-3.0, label="w1")
    x2 = Value(0.0, label="x2")
    w2 = Value(1.0, label="w2")
    res1 = x1 * w1
    res1.label = "x1*w1"
    res2 = x2 * w2
    res2.label = "x2*w2"
    sum_res = res1 + res2
    sum_res.label = "x1*w1 + x2*w2"
    b = Value(6.8813735870195432, label="b")
    logit = sum_res + b
    logit.label = "logit"
    o = logit.tanh()
    o.label = "o"
    
    print(f"{o = }")

    dot = graph.draw_dot(o)
    svg_bytes = dot.pipe(format="svg")
    print(type(svg_bytes).__name__)
    print(svg_bytes[:15])

    # dot.render("results/w4_t8_perceptron_tanh", format="svg", view=True)
    return 0
