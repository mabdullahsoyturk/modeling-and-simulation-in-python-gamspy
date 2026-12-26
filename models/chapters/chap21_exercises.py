"""Penny thrown down faster than its terminal velocity, and drag of a quarter, exercises 1 and 2 (chap21.ipynb).

Exercise 1: initial velocity -30 m/s. Exercise 2: a quarter (5.67 g, 24.26 mm) falls for 19.1 s; its terminal
velocity is a free variable of the equation system.
"""

from chap21_penny_drag import drop


def solve():
    fast = drop(v_init=-30, v_term=18)
    quarter = drop(mass=5.67e-3, diameter=24.26e-3, flight_time=19.1)
    return {"t_fast": fast["t"], "v_fast": fast["v"], "v_term": quarter["v_term"], "C_d": quarter["C_d"]}


if __name__ == "__main__":
    print(solve())
