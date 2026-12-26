"""Total infections for 11 contact rates and 4 recovery rates (chapters/chap13.ipynb).

The 44 simulations are one equation system indexed by both parameters (see _sir.py).
"""

from _sir import sweep


def solve():
    total, _ = sweep(betas=[0.1 * k for k in range(1, 12)], gammas=[0.1, 0.3, 0.5, 0.7])
    return {"total_infected": total}


if __name__ == "__main__":
    print(solve())
