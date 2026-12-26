"""Penny dropped without air resistance, as a differential equation (chapters/chap20.ipynb).

Trapezoidal rule with 100 steps, which is exact for this problem. First the penny falls for 10 s, regardless
of the ground; then the end time is a free variable that is determined by the event y = 0.
"""

import gamspy as gp
from _ode import trapezoid

N = 100


def solve():
    m = gp.Container()
    n = gp.Set(m, "n", records=range(N + 1), description="time grid")
    g = gp.Parameter(m, "g", records=9.8)

    h = gp.Variable(m, "h", type="positive", description="step (s)")
    y = gp.Variable(m, "y", domain=n, description="height (m)")
    v = gp.Variable(m, "v", domain=n, description="velocity (m/s)")
    fall = trapezoid(n, h, {y: lambda i: v[i], v: lambda i: -g})
    y.fx["0"] = 381
    v.fx["0"] = 0

    penny = gp.Model(m, "penny", equations=fall, problem="CNS")
    h.fx = 10 / N
    penny.solve(solver="CONOPT")
    assert penny.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), penny.status
    y_10 = float(y.toDense()[-1])

    h.lo, h.up = 0.001, 1
    y.fx[str(N)] = 0
    penny.solve(solver="CONOPT")
    assert penny.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), penny.status
    return {"y_10": y_10, "t_end": N * float(h.toValue()), "v_end": float(v.toDense()[-1])}


if __name__ == "__main__":
    print(solve())
