"""Flight of a baseball with air resistance (chapters/chap22.ipynb).

Trapezoidal rule with 400 steps (see _baseball.py); the flight time is determined by the event y = 0.
"""

import math

from _baseball import range_of


def solve():
    flight = range_of(degrees=45, speed=40)
    return {
        **flight,
        "speed": math.hypot(flight["vx"], flight["vy"]),
        "angle": math.degrees(math.atan2(flight["vy"], flight["vx"])),
    }


if __name__ == "__main__":
    print(solve())
