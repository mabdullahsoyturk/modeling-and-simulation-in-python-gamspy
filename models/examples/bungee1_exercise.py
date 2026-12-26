"""Cord length for a bungee dunk, i.e. a lowest point at height 0, exercise (examples/bungee1.ipynb)."""

from bungee1 import jump


def solve():
    return jump(y_low=0)


if __name__ == "__main__":
    print(solve())
