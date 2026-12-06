from dl_lib.engine.mlp import MLP


def main() -> int:
    mlp = MLP(3, [4, 4, 1])
    params = mlp.parameters()

    print(f"Number of parameters: {len(params)}")
    print(f"First three parameters: {[val.data for val in params[:3]]}")

    return 0
