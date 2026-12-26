"""Orbit of the Earth around the Sun for one year (examples/orbit.ipynb).

Trapezoidal rule with 8000 steps, in units of the initial distance and sqrt(r_0^3 / (G M)). Returns the final
position and its distance from the start in million km. The exercises on tolerances and methods of the ODE solver
have no counterpart here.
"""

import math

import gamspy as gp
from _ode import trapezoid

N = 8000


def solve():
    r_0, v_0, t_end = 147.09e9, 30.29e3, 3.154e7
    time_unit = math.sqrt(r_0**3 / (6.6743e-11 * 1.989e30))

    m = gp.Container()
    n = gp.Set(m, "n", records=range(N + 1), description="time grid")
    h = t_end / time_unit / N
    x, y, vx, vy = (gp.Variable(m, name, domain=n) for name in ("x", "y", "vx", "vy"))

    def cube(i):
        return gp.math.rpower(gp.math.sqr(x[i]) + gp.math.sqr(y[i]), 1.5)

    motion = trapezoid(
        n,
        h,
        {
            x: lambda i: vx[i],
            y: lambda i: vy[i],
            vx: lambda i: -x[i] / cube(i),
            vy: lambda i: -y[i] / cube(i),
        },
    )
    angle = (gp.Ord(n) - 1) / N * 2 * math.pi
    x.l[n] = gp.math.cos(angle)
    y.l[n] = -gp.math.sin(angle)
    vx.l[n] = -gp.math.sin(angle)
    vy.l[n] = -gp.math.cos(angle)
    x.fx["0"] = 1
    y.fx["0"] = 0
    vx.fx["0"] = 0
    vy.fx["0"] = -v_0 * time_unit / r_0

    orbit = gp.Model(m, "orbit", equations=motion, problem="CNS")
    orbit.solve(solver="CONOPT")
    assert orbit.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), orbit.status
    x_end, y_end = (float(v.toDense()[-1]) * r_0 / 1e9 for v in (x, y))
    return {"x": x_end, "y": y_end, "offset": math.hypot(x_end - r_0 / 1e9, y_end)}


if __name__ == "__main__":
    print(solve())
