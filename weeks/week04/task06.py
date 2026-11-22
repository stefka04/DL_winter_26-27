from dl_lib.engine.value import Value


def calculate_output_data(
    a: float = 2.0, b: float = -3.0, c: float = 10.0, f: float = 5.0
) -> float:
    e = a * b
    d = c + e
    output = d * f

    return output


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

    output.grad = 1.0
    f.grad = d.data
    d.grad = f.data
    c.grad = d.grad
    e.grad = d.grad
    a.grad = e.grad * b.data
    b.grad = e.grad * a.data

    print(f"L before step: {output.data}")

    learning_rate = 0.01
    output_after_step = calculate_output_data(
        a.data - a.grad * learning_rate,
        b.data - b.grad * learning_rate,
        c.data - c.grad * learning_rate,
        f.data - f.grad * learning_rate,
    )
    print(f"L after step: {output_after_step}")

    return 0
