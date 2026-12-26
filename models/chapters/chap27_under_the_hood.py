"""The differential equation dy/dt = y sin(t), y(0) = 1 (chapters/chap27.ipynb).

The chapter uses it to show how run_solve_ivp works. Trapezoidal rule with 1000 steps on [0, 3].
"""

import gamspy as gp
from _ode import trapezoid

N = 1000


def solve():
    m = gp.Container()
    n = gp.Set(m, "n", records=range(N + 1), description="time grid")
    h = 3 / N
    sine = gp.Parameter(m, "sine", domain=n)
    sine[n] = gp.math.sin((gp.Ord(n) - 1) * h)
    y = gp.Variable(m, "y", domain=n)
    ode = trapezoid(n, h, {y: lambda i: y[i] * sine[i]})
    y.fx["0"] = 1

    model = gp.Model(m, "ode", equations=ode, problem="CNS")
    model.solve(solver="CONOPT")
    assert model.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), model.status
    return {"y_3": float(y.toDense()[-1])}


if __name__ == "__main__":
    print(solve())
