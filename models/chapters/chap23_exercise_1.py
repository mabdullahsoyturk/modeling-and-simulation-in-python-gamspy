"""Minimum speed of a home run in Fenway Park, exercise 1 (chapters/chap23.ipynb).

The flight ends at the wall, 310 feet away. First the height at the wall is maximised over the launch angle for
a speed of 40 m/s. The notebook then searches the speed for which this maximum equals the height of the wall
(37 feet); that is the minimum speed, which one nonlinear program finds together with the angle. Local optima.
"""

import math

from _baseball import FOOT, Flights


def solve():
    flights = Flights()
    flights.guess([45], 40)
    flights.angle.lo["f0"], flights.angle.up["f0"] = math.radians(20), math.radians(70)
    flights.x.fx["f0", flights.last] = 310 * FOOT
    flights.speed.fx["f0"] = 40
    height = flights.solve(problem="NLP", sense="max", objective=flights.y["f0", flights.last])
    angle_40 = math.degrees(flights.angle.toDict()["f0"])

    flights.speed.lo["f0"], flights.speed.up["f0"] = 30, 60
    flights.y.fx["f0", flights.last] = 37 * FOOT
    speed = flights.solve(problem="NLP", sense="min", objective=flights.speed["f0"])
    return {
        "objective": speed,
        "angle": math.degrees(flights.angle.toDict()["f0"]),
        "height_40": height,
        "angle_40": angle_40,
    }


if __name__ == "__main__":
    print(solve())
