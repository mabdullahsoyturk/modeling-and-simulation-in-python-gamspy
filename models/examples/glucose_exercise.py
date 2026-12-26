"""Sensitivity of the glucose fit to the starting guess, exercise (examples/glucose.ipynb)."""

from glucose import fit

STARTS = [(270, 0.02, 0.02, 1.5e-05), (250, 0.03, 0.03, 1e-05)]


def solve():
    fits = [fit(*start) for start in STARTS]
    return {"objectives": [f["objective"] for f in fits], "fits": fits}


if __name__ == "__main__":
    print(solve())
