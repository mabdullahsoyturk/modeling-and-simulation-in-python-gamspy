"""Penny dropped from the Empire State Building with air resistance (chapters/chap21.ipynb).

Trapezoidal rule with 1000 steps; the end time is determined by the event y = 0. The coefficient of drag
follows from the terminal velocity.
"""

import math

import gamspy as gp
from _ode import trapezoid

N = 1000


def drop(mass=0.0025, diameter=0.019, v_init=0, v_term=None, flight_time=None):
    """Drop a coin from 381 m; give either its terminal velocity or its flight time."""
    m = gp.Container()
    n = gp.Set(m, "n", records=range(N + 1), description="time grid")
    g = gp.Parameter(m, "g", records=9.8)
    rho = gp.Parameter(m, "rho", records=1.2, description="density of air (kg/m3)")
    area = gp.Parameter(m, "area", records=math.pi * (diameter / 2) ** 2)

    h = gp.Variable(m, "h", type="positive", description="step (s)")
    v_t = gp.Variable(m, "v_t", type="positive", description="terminal velocity (m/s)")
    C_d = gp.Variable(m, "C_d", type="positive", description="coefficient of drag")
    y = gp.Variable(m, "y", domain=n, description="height (m)")
    v = gp.Variable(m, "v", domain=n, description="velocity (m/s)")

    terminal = gp.Equation(m, "terminal", definition=C_d * rho * area * gp.math.sqr(v_t) == 2 * mass * g)
    fall = trapezoid(n, h, {y: lambda i: v[i], v: lambda i: -g + rho * gp.math.sqr(v[i]) * C_d * area / 2 / mass})
    y.fx["0"] = 381
    v.fx["0"] = v_init
    y.fx[str(N)] = 0
    y.l[n].where[~n.first & ~n.last] = 381 * (1 - (gp.Ord(n) - 1) / N)
    v.l[n].where[~n.first] = -18
    C_d.l = 0.4
    v_t.lo = 1
    v_t.l = 18
    h.l = 20 / N
    if v_term is not None:
        v_t.fx = v_term
    if flight_time is not None:
        h.fx = flight_time / N

    coin = gp.Model(m, "coin", equations=[terminal, *fall], problem="CNS")
    coin.solve(solver="CONOPT")
    assert coin.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), coin.status
    return {
        "t": N * float(h.toValue()),
        "v": float(v.toDense()[-1]),
        "v_term": float(v_t.toValue()),
        "C_d": float(C_d.toValue()),
    }


def solve():
    penny = drop(v_term=18)
    return {"C_d": penny["C_d"], "t_sidewalk": penny["t"], "v_sidewalk": penny["v"]}


if __name__ == "__main__":
    print(solve())
