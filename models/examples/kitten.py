"""Kitten that unrolls 47 m of toilet paper with a constant force (examples/kitten.ipynb).

Trapezoidal rule with 1000 steps; the end time is determined by the event y = L.
"""

import math

import gamspy as gp
from _ode import trapezoid

N = 1000


def solve():
    m = gp.Container()
    n = gp.Set(m, "n", records=range(N + 1), description="time grid")
    r_min, r_max, m_core, m_roll, length, tension = 0.02, 0.055, 15e-3, 215e-3, 47, 0.002
    k = (r_max**2 - r_min**2) / 2 / length  # decrease of the radius per radian
    density = m_roll / (math.pi * (r_max**2 - r_min**2))

    h = gp.Variable(m, "h", type="positive", description="step (s)")
    theta = gp.Variable(m, "theta", domain=n, description="angle (rad)")
    omega = gp.Variable(m, "omega", domain=n, description="angular velocity (rad/s)")
    y = gp.Variable(m, "y", domain=n, description="unrolled length (m)")
    r = gp.Variable(m, "r", domain=n, description="radius (m)")

    def inertia(i):
        return m_core * r_min**2 + math.pi * density / 2 * (gp.math.power(r[i], 4) - r_min**4)

    trapezoid(
        n,
        h,
        {
            theta: lambda i: omega[i],
            omega: lambda i: tension * r[i] / inertia(i),
            y: lambda i: r[i] * omega[i],
            r: lambda i: -k * omega[i],
        },
    )
    s = (gp.Ord(n) - 1) / N
    theta.fx["0"] = 0
    omega.fx["0"] = 0
    y.fx["0"] = 0
    y.fx[str(N)] = length
    r.lo[n] = r_min / 2
    r.fx["0"] = r_max
    r.l[n].where[~n.first] = r_max - (r_max - r_min) * gp.math.sqr(s)
    omega.l[n].where[~n.first] = 40 * s
    theta.l[n].where[~n.first] = 1200 * gp.math.sqr(s)
    y.l[n].where[~n.first & ~n.last] = length * gp.math.sqr(s)
    h.l = 70 / N

    roll = gp.Model(m, "roll", equations=m.getEquations(), problem="CNS")
    roll.solve(solver="CONOPT")
    assert roll.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), roll.status
    return {
        "t_end": N * float(h.toValue()),
        "theta": float(theta.toDense()[-1]),
        "omega": float(omega.toDense()[-1]),
        "r": float(r.toDense()[-1]),
    }


if __name__ == "__main__":
    print(solve())
