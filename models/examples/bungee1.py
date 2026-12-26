"""Bungee jump from 80 m with a cord modelled as a spring (examples/bungee1.ipynb).

The cord pulls only when it is stretched. Instead of a switch in the equations the jump is split into two phases
with free lengths: free fall until the cord is taut, and stretching until the lowest point, where the velocity
is 0. The jumper only moves down in this time, so drag always points up. Trapezoidal rule, 200 steps per phase.
"""

import gamspy as gp
from _ode import trapezoid

N = 200
Y_ATTACH = 80


def jump(L=None, y_low=None):
    """Simulate the jump; give either the length of the cord or the height of the lowest point."""
    m = gp.Container()
    n = gp.Set(m, "n", records=range(N + 1), description="time grid of a phase")
    p = gp.Set(m, "p", records=["fall", "stretch"], description="phases")
    g = gp.Parameter(m, "g", records=9.8)
    mass = gp.Parameter(m, "mass", records=75)
    k = gp.Parameter(m, "k", records=40, description="spring constant (N/m)")
    drag = gp.Parameter(m, "drag", description="rho * C_d * area / 2, from the terminal velocity of 60 m/s")
    drag[...] = mass * g / 60**2

    length = gp.Variable(m, "length", type="positive", description="length of the cord (m)")
    h = gp.Variable(m, "h", type="positive", domain=p, description="step (s)")
    y = gp.Variable(m, "y", domain=[p, n], description="height (m)")
    v = gp.Variable(m, "v", domain=[p, n], description="velocity (m/s)")

    def acceleration(i):
        spring = (k * (Y_ATTACH - y[p, i] - length)).where[p.last]
        return -g + (drag * gp.math.sqr(v[p, i]) + spring) / mass

    motion = trapezoid(n, h, {y: lambda i: v[p, i], v: acceleration}, over=p)
    taut = gp.Equation(m, "taut", definition=y["fall", str(N)] == Y_ATTACH - length)
    link_y = gp.Equation(m, "link_y", definition=y["stretch", "0"] == y["fall", str(N)])
    link_v = gp.Equation(m, "link_v", definition=v["stretch", "0"] == v["fall", str(N)])
    y.fx["fall", "0"] = Y_ATTACH
    v.fx["fall", "0"] = 0
    v.fx["stretch", str(N)] = 0
    h.l[p] = 2.5 / N
    length.l = 25
    s = (gp.Ord(n) - 1) / N
    y.l["fall", n].where[~n.first] = Y_ATTACH - 25 * s
    y.l["stretch", n] = (Y_ATTACH - 25) * (1 - s)
    v.l["fall", n].where[~n.first] = -20 * s
    v.l["stretch", n].where[~n.last] = -20 * (1 - s)
    if L is not None:
        length.fx = L
    if y_low is not None:
        y.fx["stretch", str(N)] = y_low

    bungee = gp.Model(m, "bungee", equations=[*motion, taut, link_y, link_v], problem="CNS")
    bungee.solve(solver="CONOPT")
    assert bungee.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), bungee.status
    lowest = y.toDict()["stretch", str(N)]
    return {
        "L": float(length.toValue()),
        "t_low": N * sum(h.toDict().values()),
        "y_low": lowest,
        "max_acceleration": -9.8 + 40 * (Y_ATTACH - lowest - float(length.toValue())) / 75,
    }


def solve():
    return jump(L=25)


if __name__ == "__main__":
    print(solve())
