import matplotlib.pyplot as plt
import torch

from dl_lib.nn.normalization import LayerNorm


def print_first_subtask():
    x = torch.tensor(
        [
            [4.0820, 0.4131, -3.3576, 2.1369],
            [-1.1690, -1.7972, 1.8067, 2.6761],
            [-0.4385, 0.1933, -0.1933, 1.3641],
        ]
    )
    print(f"{x = }")
    layer_norm = LayerNorm(4)
    layer_norm.train()
    y_train = layer_norm(x)
    print(f"Training: {layer_norm(x) = }")
    layer_norm.eval()
    y_eval = layer_norm(x)
    print(f"Evaluating: {layer_norm(x) = }")
    print(f"Identical regardless of mode: {torch.allclose(y_train, y_eval)}")


def main() -> int:
    print_first_subtask()
    x_fixed = torch.tensor([[1.18]])
    layer_norm = LayerNorm(1)
    batch_sizes = [2, 8, 64]
    trials = 30
    stds = []
    layer_norm.train()
    torch.manual_seed(42)
    for batch_size in batch_sizes:
        normalized_fixed_results = []

        for _ in range(trials):
            random_samples = torch.randn(batch_size - 1, 1)
            batch = torch.cat([x_fixed, random_samples], dim=0)
            normalized_batch = layer_norm(batch)

            normalized_fixed_results.append(normalized_batch[0, 0].item())

        std = torch.tensor(normalized_fixed_results).std(unbiased=False).item()
        stds.append(std)

    for i in reversed(range(len(batch_sizes))):
        print(
            f"Batch size {batch_sizes[i]}: std of LayerNorm(x_fixed) across {trials} random batches = {stds[i]:.4f}"
        )

    figure, axis = plt.subplots()
    axis.plot(
        batch_sizes,
        stds,
        marker="o",
    )
    axis.set_title("LayerNorm's output for one example ignores its batchmates entirely")
    axis.set_xlabel("Batch size")
    axis.set_ylabel("Std of normalized output for the same example")
    figure.tight_layout()

    figure.savefig("results/w07_task07_layernorm_stable.png")
    plt.show()

    return 0
