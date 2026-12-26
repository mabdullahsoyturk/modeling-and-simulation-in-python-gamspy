"""Launch angle that maximises the range of a baseball (chapters/chap23.ipynb).

The sweep over 21 angles is one equation system indexed by the angle. For the maximum the angle is a decision
variable of a nonlinear program, together with the discretised flight (see _baseball.py). Local optimum.
"""

import math

from _baseball import Flights


def solve():
    angles = [20 + 3 * k for k in range(21)]
    sweep = Flights(count=len(angles))
    sweep.guess(angles, 40)
    sweep.angle.fx[sweep.f] = sweep.angle.l[sweep.f]
    sweep.speed.fx[sweep.f] = 40
    sweep.y.fx[sweep.f, sweep.last] = 0
    sweep.solve()

    best = Flights()
    best.guess([45], 40)
    best.speed.fx["f0"] = 40
    best.angle.lo["f0"], best.angle.up["f0"] = 0, math.pi / 2
    best.y.fx["f0", best.last] = 0
    distance = best.solve(problem="NLP", sense="max", objective=best.x["f0", best.last])
    return {
        "objective": distance,
        "angle": math.degrees(best.angle.toDict()["f0"]),
        "sweep": [sweep.landing(k)["x_dist"] for k in range(len(angles))],
    }


if __name__ == "__main__":
    print(solve())
