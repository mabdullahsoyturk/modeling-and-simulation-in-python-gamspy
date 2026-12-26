"""Rolling the paper at constant linear velocity, exercise 1 (chapters/chap24.ipynb).

The velocity is the largest one of the chapter, estimated there with a finite difference over the last of 100
steps. The angular velocity now depends on the radius. Trapezoidal rule with 100 steps.
"""

from chap24_toilet_paper import N, roll
from chap24_toilet_paper import solve as chapter


def solve():
    velocity = chapter()["max_linear_velocity"]
    h, _, _, r = roll(linear_velocity=velocity)
    return {"max_linear_velocity": velocity, "t_end": N * h, "r_end": r[-1]}


if __name__ == "__main__":
    print(solve())
