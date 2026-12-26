"""Initial vertical speed for a final height of 1.5 m, exercise (examples/throwingaxe.ipynb).

The other initial conditions are kept: the final angle of -5 rad is already a little past vertical (-3 pi / 2).
"""

from throwingaxe import throw


def solve():
    flight = throw(y_final=1.5)
    return {"vy": flight["vy"][0], "y": flight["y"][-1], "theta": flight["theta"][-1]}


if __name__ == "__main__":
    print(solve())
