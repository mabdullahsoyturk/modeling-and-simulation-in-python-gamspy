"""Baseball with a coefficient of drag that depends on the speed, exercise 3 (chapters/chap22.ipynb).

The digitised measurements are interpolated linearly. In the model the interpolation is written as a line plus
one max(0, speed - breakpoint) term for each change of slope, which makes the problem a DNLP. It has as many
equations as variables, so the objective (the step) is only a formality.
"""

import csv
import math

import gamspy as gp
from _baseball import Flights
from _data import DATA

MPH = 0.44704  # m/s


def drag_coefficient():
    """Return a function that maps the speed (m/s) to the interpolated coefficient of drag."""
    with open(DATA / "baseball_drag.csv") as file:
        rows = [(float(r["Velocity in mph"]) * MPH, float(r["Drag coefficient"])) for r in csv.DictReader(file)]
    slopes = [(c1 - c0) / (v1 - v0) for (v0, c0), (v1, c1) in zip(rows, rows[1:])]
    v0, c0 = rows[0]

    def coefficient(speed):
        kinks = [(v, right - left) for (v, _), left, right in zip(rows[1:], slopes, slopes[1:])]
        return c0 + slopes[0] * (speed - v0) + sum(d * gp.math.Max(0, speed - v) for v, d in kinks)

    return coefficient


def solve():
    flights = Flights(C_d=drag_coefficient())
    flights.guess([45], 40)
    flights.angle.fx["f0"] = math.radians(45)
    flights.speed.fx["f0"] = 40
    flights.y.fx["f0", flights.last] = 0
    flights.solve(problem="DNLP", sense="min", objective=flights.h["f0"])
    return flights.landing()


if __name__ == "__main__":
    print(solve())
