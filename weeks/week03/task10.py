import numpy as np

from dl_lib.activations import functional as activations_functional
from dl_lib.losses import functional as losses_functional
from dl_lib.perceptron import datasets, training
from dl_lib.perceptron.perceptron import Perceptron


def main() -> int:
    epochs = 100000
    nand_dataset = datasets.nand_dataset()
    nand_model = Perceptron(
        2,
        low=-1.0,
        high=1.0,
        use_bias=True,
        seed=42,
        activation=activations_functional.sigmoid,
    )

    train_result = training.train(
        nand_model,
        nand_dataset,
        learning_rate=0.1,
        epochs=epochs,
        loss=losses_functional.binary_cross_entropy,
        log_every=10000,
    )

    for epoch, loss in train_result:
        print(f"  epoch {epoch}: loss={loss:.6f}")

    print(
        f"NAND gate - final weights: {nand_model.weights}, bias:{nand_model.bias:.6f}"
    )
    print("NAND gate - predictions:")

    x = np.array([tup[0] for tup in nand_dataset])
    y_true = np.array([tup[1] for tup in nand_dataset])

    predictions = nand_model.forward(x)
    for i in np.arange(y_true.size):
        print(
            f"  NAND ({x[i][0]}, {x[i][1]}) = {y_true[i]} -> predicted {predictions[i]:.6f}"
        )

    return 0
