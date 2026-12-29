import matplotlib.pyplot as plt
import torch

from dl_lib.nn.normalization import BatchNorm1d


def main() -> int:
    x_fixed = torch.tensor([[1.18]])
    batch_norm = BatchNorm1d(1)
    batch_sizes = [2, 8, 64]
    trials = 30
    stds = []
    batch_norm.train()
    torch.manual_seed(42)
    for batch_size in batch_sizes:
        normalized_fixed_results = []

        for _ in range(trials):
            random_samples = torch.randn(batch_size - 1, 1)
            batch = torch.cat([x_fixed, random_samples], dim=0)
            normalized_batch = batch_norm(batch)

            normalized_fixed_results.append(normalized_batch[0, 0].item())

        std = torch.tensor(normalized_fixed_results).std(unbiased=False).item()
        stds.append(std)

    for i in reversed(range(len(batch_sizes))):
        print(
            f"Batch size {batch_sizes[i]}: std of BatchNorm1d(x_fixed) across {trials} random batches = {stds[i]:.4f}"
        )

    figure, axis = plt.subplots()
    axis.plot(
        batch_sizes,
        stds,
        marker="o",
    )
    axis.set_title("BatchNorm1's output relative to size of batch")
    axis.set_xlabel("Batch size")
    axis.set_ylabel("Std of normalized output for the same example")
    figure.tight_layout()

    figure.savefig("results/w07_task06_batchnorm_batch_size.png")
    plt.show()

    return 0
