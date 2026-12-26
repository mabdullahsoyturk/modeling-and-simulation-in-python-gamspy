"""Glucose minimal model with given parameters (chapters/chap18.ipynb).

Two versions, as in the chapter: the difference equations of run_simulation (Euler, step 2 min), and the
differential equations, discretised here with the trapezoidal rule and a step of 0.25 min. The measured
insulin concentration is interpolated linearly in both.
"""

import gamspy as gp
import numpy as np
from _data import glucose_insulin
from _ode import trapezoid

TIMES = [20, 60, 182]


def simulate(dt, euler):
    """Return the glucose level G and the remote insulin X on the grid 0, dt, ..., 182 min."""
    times, glucose, insulin = glucose_insulin()
    steps = round(times[-1] / dt)
    grid = np.interp(np.arange(steps + 1) * dt, times, insulin)

    m = gp.Container()
    n = gp.Set(m, "n", records=range(steps + 1), description="time grid")
    I = gp.Parameter(m, "I", domain=n, records=grid, description="insulin (microU/mL)")  # noqa: E741
    Gb = gp.Parameter(m, "Gb", records=glucose[0], description="basal glucose")
    Ib = gp.Parameter(m, "Ib", records=insulin[0], description="basal insulin")
    k1 = gp.Parameter(m, "k1", records=0.02)
    k2 = gp.Parameter(m, "k2", records=0.02)
    k3 = gp.Parameter(m, "k3", records=1.5e-05)

    G = gp.Variable(m, "G", domain=n, description="glucose (mg/dL)")
    X = gp.Variable(m, "X", domain=n, description="insulin in tissue fluid")

    def dG(i):
        return -k1 * (G[i] - Gb) - X[i] * G[i]

    def dX(i):
        return k3 * (I[i] - Ib) - k2 * X[i]

    if euler:
        step_G = gp.Equation(m, "step_G", domain=n)
        step_X = gp.Equation(m, "step_X", domain=n)
        step_G[n].where[~n.last] = G[n.lead(1)] == G[n] + dt * dG(n)
        step_X[n].where[~n.last] = X[n.lead(1)] == X[n] + dt * dX(n)
    else:
        trapezoid(n, dt, {G: dG, X: dX})
    G.fx["0"] = 270
    X.fx["0"] = 0
    G.l[n] = 100

    minimal = gp.Model(m, "minimal", equations=m.getEquations(), problem="CNS")
    minimal.solve(solver="CONOPT")
    assert minimal.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), minimal.status
    return G.toDense(), X.toDense()


def solve():
    result = {}
    for name, dt, euler in (("euler", 2, True), ("ode", 0.25, False)):
        G, X = simulate(dt, euler)
        result[name] = {"G": [G[round(t / dt)] for t in TIMES], "X": [X[round(t / dt)] for t in TIMES]}
    return result


if __name__ == "__main__":
    print(solve())
