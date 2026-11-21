import numpy as np


def build_arrays() -> None:
    vector = np.array([1, 2, 3, 4, 5])
    print(
        f"1D array (vector): shape={vector.shape}, dtype={vector.dtype}, ndim={vector.ndim}, size={vector.size}"
    )
    print(vector)
    print()

    matrix = np.array([[1, 2, 3], [4, 5, 6]])
    print(
        f"2D array (matrix): shape={matrix.shape}, dtype={matrix.dtype}, ndim={matrix.ndim}, size={matrix.size}"
    )
    print(matrix)
    print()

    volume = np.arange(24).reshape(2, 3, 4)

    print(
        f"3D array (volume): shape={volume.shape}, dtype={volume.dtype}, ndim={volume.ndim}, size={volume.size}"
    )
    print(volume)
    print()


def main() -> int:
    build_arrays()
    return 0
