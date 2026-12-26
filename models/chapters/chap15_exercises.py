"""Milk that warms up to 20 degrees in 15 minutes, exercises 1 and 2 (chapters/chap15.ipynb)."""

from chap15_coffee_cooling import cooling


def solve():
    simulated, r_milk = cooling(T_init=5, t_end=15, r_guess=0.1, T_final=20)
    return {"T_final": simulated, "r_milk": r_milk}


if __name__ == "__main__":
    print(solve())
