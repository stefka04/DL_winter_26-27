from abc import abstractmethod

import torch


class Module:
    def __init__(self):
        self.training = True

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        pass

    def __call__(self, tensor) -> torch.Tensor:
        return self.forward(tensor)

    def train(self):
        self.training = True

        return self

    def eval(self):
        self.training = False

        return self

    def parameters(self) -> list:
        return []
