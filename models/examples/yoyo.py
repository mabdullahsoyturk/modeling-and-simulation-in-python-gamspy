"""Descent of a yo-yo (examples/yoyo.ipynb and chapters/chap26.ipynb).

Chapter 26 solves the equations for tension, linear and angular acceleration symbolically and the case study puts
the result into a slope function. Here the three equations stay in the model as they are, together with the
trapezoidal rule (1000 steps) for the motion. The end time is determined by the event y = 0.
"""

import gamspy as gp
from _ode import trapezoid

N = 1000


def solve():
    m = gp.Container()
    n = gp.Set(m, "n", records=range(N + 1), description="time grid")
    r_min, r_max, r_out, mass, length, g = 8e-3, 16e-3, 35e-3, 50e-3, 1, 9.8
    inertia = mass * r_out**2 / 2
    k = (r_max**2 - r_min**2) / 2 / length

    h = gp.Variable(m, "h", type="positive", description="step (s)")
    theta = gp.Variable(m, "theta", domain=n, description="angle (rad)")
    omega = gp.Variable(m, "omega", domain=n, description="angular velocity (rad/s)")
    y = gp.Variable(m, "y", domain=n, description="length of the rolled string (m)")
    v = gp.Variable(m, "v", domain=n, description="velocity (m/s)")
    r = gp.Variable(m, "r", type="positive", domain=n, description="radius of the rolled string (m)")
    T = gp.Variable(m, "tension", domain=n, description="tension (N)")
    a = gp.Variable(m, "a", domain=n, description="acceleration (m/s2)")
    alpha = gp.Variable(m, "alpha", domain=n, description="angular acceleration (rad/s2)")

    radius, rolling, forces, torques = (
        gp.Equation(m, name, domain=n) for name in ("radius", "rolling", "forces", "torques")
    )
    radius[n] = gp.math.sqr(r[n]) * 1e4 == (2 * k * y[n] + r_min**2) * 1e4
    rolling[n] = a[n] == -r[n] * alpha[n]
    forces[n] = T[n] - mass * g == mass * a[n]
    torques[n] = T[n] * r[n] * 1e3 == inertia * alpha[n] * 1e3
    trapezoid(n, h, {theta: lambda i: omega[i], omega: lambda i: alpha[i], y: lambda i: v[i], v: lambda i: a[i]})
    s = (gp.Ord(n) - 1) / N
    theta.fx["0"], omega.fx["0"], v.fx["0"] = 0, 0, 0
    y.fx["0"] = length
    y.fx[str(N)] = 0
    y.l[n].where[~n.first & ~n.last] = 1 - gp.math.sqr(s)
    r.lo[n] = r_min / 4
    r.l[n] = r_max - (r_max - r_min) * s
    alpha.l[n] = 170
    a.l[n] = -2
    T.l[n] = 0.4
    h.l = 0.9 / N

    model = gp.Model(m, "yoyo", equations=m.getEquations(), problem="CNS")
    model.solve(solver="CONOPT")
    assert model.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), model.status
    final = {name: float(x.toDense()[-1]) for name, x in (("theta", theta), ("omega", omega), ("v", v))}
    start = {name: float(x.toDense()[0]) for name, x in (("T", T), ("a", a), ("alpha", alpha))}
    return {"t_end": N * float(h.toValue()), **final, "start": start}


if __name__ == "__main__":
    print(solve())
