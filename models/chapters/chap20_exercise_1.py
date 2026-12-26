"""Time for a stopped Earth to fall into the Sun, exercise 1 (chapters/chap20.ipynb).

The fall ends when the surfaces touch. The velocity grows without bound near the Sun, so time is not used as
the independent variable: with dt = r ds and w = r v the equations of motion are

    dt/ds = r,   dr/ds = w,   dw/ds = w^2 / r - 1

in units of the initial distance and sqrt(r_0^3 / (G M)). They are discretised with the trapezoidal rule and
1000 steps; the step is a free variable.
"""

import math

import gamspy as gp
from _ode import trapezoid

N = 1000
GM = 6.6743e-11 * 1.989e30  # gravitational constant times mass of the Sun (m3/s2)
R_0 = 147.09e9  # initial distance (m), as in examples/orbit.ipynb
R_END = 6.957e8 + 6.371e6  # radius of the Sun plus radius of the Earth (m)


def solve():
    m = gp.Container()
    n = gp.Set(m, "n", records=range(N + 1), description="grid")
    ds = gp.Variable(m, "ds", type="positive", description="step")
    t = gp.Variable(m, "t", domain=n, description="time")
    r = gp.Variable(m, "r", type="positive", domain=n, description="distance")
    w = gp.Variable(m, "w", domain=n, description="distance times velocity")
    fall = trapezoid(n, ds, {t: lambda i: r[i], r: lambda i: w[i], w: lambda i: gp.math.sqr(w[i]) / r[i] - 1})

    t.fx["0"] = 0
    r.lo[n] = 1e-3
    r.fx["0"] = 1
    w.fx["0"] = 0
    r.fx[str(N)] = R_END / R_0
    ds.l = 2.2 / N
    r.l[n].where[~n.first & ~n.last] = 1 - gp.math.sqr((gp.Ord(n) - 1) / N) * (1 - R_END / R_0)
    w.l[n].where[~n.first] = -0.5

    earth = gp.Model(m, "earth", equations=fall, problem="CNS")
    earth.solve(solver="CONOPT")
    assert earth.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), earth.status
    time_unit = math.sqrt(R_0**3 / GM)
    return {
        "days": float(t.toDense()[-1]) * time_unit / 86400,
        "v_end": float(w.toDense()[-1]) / float(r.toDense()[-1]) * R_0 / time_unit,
    }


if __name__ == "__main__":
    print(solve())
