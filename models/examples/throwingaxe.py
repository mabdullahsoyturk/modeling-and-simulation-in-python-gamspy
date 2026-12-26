"""Flight of a thrown axe (examples/throwingaxe.ipynb).

Trapezoidal rule with 50 steps, which is exact for constant accelerations.
"""

import gamspy as gp
from _ode import trapezoid

N = 50


def throw(y_final=None):
    """Simulate one second of flight; with y_final, the vertical speed is chosen to reach that height."""
    m = gp.Container()
    n = gp.Set(m, "n", records=range(N + 1), description="time grid")
    x, y, vx, vy, theta, omega = (gp.Variable(m, s, domain=n) for s in ("x", "y", "vx", "vy", "theta", "omega"))
    flight = trapezoid(
        n,
        1 / N,
        {
            x: lambda i: vx[i],
            y: lambda i: vy[i],
            vx: lambda i: 0,
            vy: lambda i: -9.8,
            theta: lambda i: omega[i],
            omega: lambda i: 0,
        },
    )
    start = {x: 0, y: 2, vx: 8, vy: 4, theta: 2, omega: -7}
    for variable, value in start.items():
        variable.fx["0"] = value
    if y_final is not None:
        vy.lo["0"], vy.up["0"] = 0, 20
        y.fx[str(N)] = y_final

    axe = gp.Model(m, "axe", equations=flight, problem="CNS")
    axe.solve(solver="CONOPT")
    assert axe.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), axe.status
    return {variable.name: variable.toDense() for variable in start}


def solve():
    return {name: values[-1] for name, values in throw().items()}


if __name__ == "__main__":
    print(solve())
