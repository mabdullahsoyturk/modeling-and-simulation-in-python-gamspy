"""Teapot on a turntable: push, coast and stop, and the friction (chapters/chap25.ipynb).

Phase 1 pushes until the table has turned 0.5 rad, phase 2 coasts until it stops. Both phases are in one
equation system with free phase lengths. The trapezoidal rule (20 steps per phase) is exact for constant torque.
For the friction estimate the torque becomes a variable and the final angle is fixed to 1.5 rad.
"""

import gamspy as gp

N = 20


def turn(force=None, friction=None, theta_final=None):
    """Two-phase simulation; the unknown among force and friction is found from theta_final."""
    m = gp.Container()
    n = gp.Set(m, "n", records=range(N + 1), description="time grid of a phase")
    p = gp.Set(m, "p", records=["push", "coast"], description="phases")
    radius = gp.Parameter(m, "radius", records=0.5, description="radius of the table (m)")
    inertia = gp.Parameter(m, "inertia", description="moment of inertia (kg m2)")
    inertia[...] = 7 * 0.5**2 / 2 + 0.3 * 0.4**2

    F = gp.Variable(m, "force", type="positive", description="force (N)")
    torque = gp.Variable(m, "friction", type="positive", description="torque of friction (N m)")
    alpha = gp.Variable(m, "alpha", domain=p, description="angular acceleration (rad/s2)")
    h = gp.Variable(m, "h", type="positive", domain=p, description="step (s)")
    theta = gp.Variable(m, "theta", domain=[p, n], description="angle (rad)")
    omega = gp.Variable(m, "omega", domain=[p, n], description="angular velocity (rad/s)")

    newton = gp.Equation(m, "newton", domain=p)
    step_theta = gp.Equation(m, "step_theta", domain=[p, n])
    step_omega = gp.Equation(m, "step_omega", domain=[p, n])
    link_theta = gp.Equation(m, "link_theta")
    link_omega = gp.Equation(m, "link_omega")
    newton[p] = inertia * alpha[p] == (radius * F).where[p.first] - torque
    step_theta[p, n].where[~n.last] = theta[p, n.lead(1)] == theta[p, n] + h[p] / 2 * (
        omega[p, n] + omega[p, n.lead(1)]
    )
    step_omega[p, n].where[~n.last] = omega[p, n.lead(1)] == omega[p, n] + h[p] * alpha[p]
    link_theta[...] = theta["coast", "0"] == theta["push", str(N)]
    link_omega[...] = omega["coast", "0"] == omega["push", str(N)]

    theta.fx["push", "0"] = 0
    omega.fx["push", "0"] = 0
    theta.fx["push", str(N)] = 0.5
    omega.fx["coast", str(N)] = 0
    F.l, torque.l = 2, 0.3
    alpha.l["push"], alpha.l["coast"] = 0.7, -0.3
    h.l[p] = 2 / N
    theta.l["coast", n] = 1
    omega.l[p, n].where[(gp.Ord(p) + gp.Ord(n) > 2) & ~(p.last & n.last)] = 0.5
    if force is not None:
        F.fx = force
    if friction is not None:
        torque.fx = friction
    if theta_final is not None:
        theta.fx["coast", str(N)] = theta_final

    turntable = gp.Model(m, "turntable", equations=m.getEquations(), problem="CNS")
    turntable.solve(solver="CONOPT")
    assert turntable.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), turntable.status
    steps = h.toDict()
    return {
        "force": float(F.toValue()),
        "friction": float(torque.toValue()),
        "t_push": N * steps["push"],
        "t_stop": N * (steps["push"] + steps["coast"]),
        "theta_stop": theta.toDict()["coast", str(N)],
    }


def solve():
    result = turn(force=2, friction=0.3)
    del result["force"]
    return {**result, "friction": turn(force=2, theta_final=1.5)["friction"]}


if __name__ == "__main__":
    print(solve())
