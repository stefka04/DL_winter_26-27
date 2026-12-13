import torch

from dl_lib.nn.module import Module


class Sequential(Module):
    def __init__(self, *args):
        super().__init__()
        self.modules = [arg for arg in args]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        prev_output = x
        for module in self.modules:
            prev_output = module(prev_output)
        return prev_output

    def append(self, module: Module):
        self.modules.append(module)

    def extend(self, modules: list[Module]):
        self.modules.extend(modules)

    def insert(self, position: int, module: Module):
        self.modules.insert(position, module)

    def train(self):
        super().train()
        self.modules = [module.train() for module in self.modules]
        return self

    def eval(self):
        super().eval()
        self.modules = [module.eval() for module in self.modules]
        return self

    def parameters(self) -> list:
        result = []

        for module in self.modules:
            result += module.parameters()

        return result
