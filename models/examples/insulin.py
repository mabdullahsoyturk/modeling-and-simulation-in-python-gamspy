"""Insulin minimal model, simulated and fitted to measurements (examples/insulin.ipynb).

The exercises ask for a simulation with given parameters, a least-squares fit of I0, k, gamma and G_T, and the
two pancreatic responsivity indices. The first three measurements are ignored in the fit. Trapezoidal rule with a
step of 0.25 min; glucose is interpolated linearly. Nonconvex problem, local optimum.
"""

import gamspy as gp
import numpy as np
from _data import glucose_insulin
from _ode import trapezoid

DT = 0.25


def solve():
    times, glucose, insulin = glucose_insulin()
    steps = round(times[-1] / DT)

    m = gp.Container()
    n = gp.Set(m, "n", records=range(steps + 1), description="time grid")
    grid = np.interp(np.arange(steps + 1) * DT, times, glucose)
    G = gp.Parameter(m, "G", domain=n, records=grid, description="glucose (mg/dL)")
    time = gp.Parameter(m, "time", domain=n)
    time[n] = (gp.Ord(n) - 1) * DT
    points = [(str(round(t / DT)), i) for t, i in zip(times, insulin)]
    data = gp.Parameter(m, "data", domain=n, records=points, description="measured insulin (microU/mL)")
    used = gp.Set(m, "used", domain=n, records=[label for label, _ in points[3:]], description="points of the fit")

    I0 = gp.Variable(m, "I0", type="positive", description="initial insulin")
    k = gp.Variable(m, "k", type="positive", description="rate of disappearance")
    gamma = gp.Variable(m, "gamma", type="positive", description="1e3 times the rate of appearance")
    G_T = gp.Variable(m, "G_T", type="positive", description="glucose threshold")
    I = gp.Variable(m, "I", domain=n, description="insulin (microU/mL)")  # noqa: E741
    ode = trapezoid(n, DT, {I: lambda i: -k * I[i] + gamma / 1000 * (G[i] - G_T) * time[i]})
    initial = gp.Equation(m, "initial", definition=I["0"] == I0)
    I.l[n] = 20

    I0.fx, k.fx, gamma.fx, G_T.fx = 360, 0.25, 4, 80
    simulation = gp.Model(m, "simulation", equations=[*ode, initial], problem="CNS")
    simulation.solve(solver="CONOPT")
    assert simulation.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), simulation.status
    simulated = I.toDense()

    I0.lo, I0.up = 0, 2000
    k.lo, k.up = 0, 2
    gamma.lo, gamma.up = 0, 100
    G_T.lo, G_T.up = 0, 300
    error = gp.Sum(used, gp.math.sqr(I[used] - data[used]))
    fit = gp.Model(m, "fit", equations=[*ode, initial], problem="NLP", sense="min", objective=error)
    fit.solve(solver="CONOPT", options=gp.Options(time_limit=100))
    assert fit.status == gp.ModelStatus.OptimalLocal, fit.status
    rate = float(gamma.toValue()) / 1000
    return {
        "I_initial": [simulated[round(t / DT)] for t in (10, 52, 182)],
        "objective": fit.objective_value,
        "I0": float(I0.toValue()),
        "k": float(k.toValue()),
        "gamma": rate,
        "G_T": float(G_T.toValue()),
        "phi_1": (max(insulin) - insulin[0]) / (float(k.toValue()) * (272 - glucose[0])),
        "phi_2": rate * 1e4,
    }


if __name__ == "__main__":
    print(solve())
