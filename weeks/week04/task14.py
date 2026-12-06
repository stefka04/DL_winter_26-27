from dl_lib.engine.value import Value


def reset_grad(
    x1: Value,
    w1: Value,
    x2: Value,
    w2: Value,
    res1: Value,
    res2: Value,
    sum_res: Value,
    b: Value,
    logit: Value,
) -> None:
    x1.grad = 0.0
    w1.grad = 0.0
    x2.grad = 0.0
    w2.grad = 0.0
    res1.grad = 0.0
    res2.grad = 0.0
    sum_res.grad = 0.0
    b.grad = 0.0
    logit.grad = 0.0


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

    o = (logit.exp() + (-1 * (-1 * logit).exp())) / (logit.exp() + (-1 * logit).exp())
    o.backward()
    print(f"o (decomposed) = {o}")
    print(f"x1.grad (decomposed) = {x1.grad}")
    print(f"w1.grad (decomposed) = {w1.grad}")

    reset_grad(x1, w1, x2, w2, res1, res2, sum_res, b, logit)
    o = logit.tanh()
    o.backward()
    print(f"o (built-in tanh) = {o}")
    print(f"x1.grad (built-in tanh) = {x1.grad}")
    print(f"w1.grad (built-in tanh) = {w1.grad}")

    return 0
