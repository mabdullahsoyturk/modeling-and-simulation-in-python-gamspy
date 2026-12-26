"""Glucose minimal model with a step of 1 min instead of 2 min, exercise 1 (chapters/chap18.ipynb).

Returns the largest relative difference between the two solutions of the difference equations.
"""

from chap18_glucose_minimal_model import TIMES, simulate


def solve():
    coarse, _ = simulate(dt=2, euler=True)
    fine, _ = simulate(dt=1, euler=True)
    return {
        "G": [fine[t] for t in TIMES],
        "max_relative_error": max(abs(coarse - fine[::2]) / fine[::2]),
    }


if __name__ == "__main__":
    print(solve())
