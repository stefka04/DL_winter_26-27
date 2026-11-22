from dl_lib.engine.value import Value


def calculate_output_data(
    a_data: float = 2.0, b_data: float = -3.0, c_data: float = 10.0, f_data: float = 5.0
) -> float:
    a = Value(a_data)
    b = Value(b_data)
    c = Value(c_data)
    e = a * b
    d = c + e
    f = Value(f_data)
    output = d * f

    return output.data


def manual_der(output: Value) -> dict:
    result_dict = {}
    epsilone = 0.00001

    result_dict["a_grad"] = (
        calculate_output_data(a_data=2.0 + epsilone) - output.data
    ) / epsilone
    result_dict["b_grad"] = (
        calculate_output_data(b_data=-3.0 + epsilone) - output.data
    ) / epsilone
    result_dict["c_grad"] = (
        calculate_output_data(c_data=10.0 + epsilone) - output.data
    ) / epsilone
    result_dict["f_grad"] = (
        calculate_output_data(f_data=5.0 + epsilone) - output.data
    ) / epsilone

    return result_dict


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

    print(f"Manual gradients: a={a.grad}, b={b.grad}, c={c.grad}, f={f.grad}")

    num_grad_dict = manual_der(output)
    print(
        f"Manual gradients: a={num_grad_dict.get('a_grad')}, b={num_grad_dict.get('b_grad')}, c={num_grad_dict.get('c_grad')}, f={num_grad_dict.get('f_grad')}"
    )

    return 0
