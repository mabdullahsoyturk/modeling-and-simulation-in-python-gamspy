"""Glucose minimal model fitted to measurements (examples/glucose.ipynb).

Least-squares fit of G0, k1, k2 and k3. The first three measurements are ignored, as in the notebook. The
differential equations are constraints, discretised with the trapezoidal rule and a step of 0.25 min; insulin is
interpolated linearly. k3 and X are scaled by 1e5 and 1e2. Nonconvex problem, local optimum.
"""

import gamspy as gp
import numpy as np
from _data import glucose_insulin
from _ode import trapezoid

DT = 0.25


def fit(G0, k1, k2, k3):
    """Fit the model, starting from the given parameters."""
    times, glucose, insulin = glucose_insulin()
    steps = round(times[-1] / DT)

    m = gp.Container()
    n = gp.Set(m, "n", records=range(steps + 1), description="time grid")
    grid = np.interp(np.arange(steps + 1) * DT, times, insulin)
    I = gp.Parameter(m, "I", domain=n, records=grid, description="insulin (microU/mL)")  # noqa: E741
    points = [(str(round(t / DT)), g) for t, g in zip(times, glucose)]
    data = gp.Parameter(m, "data", domain=n, records=points, description="measured glucose (mg/dL)")
    used = gp.Set(m, "used", domain=n, records=[label for label, _ in points[3:]], description="points of the fit")
    Gb, Ib = glucose[0], insulin[0]

    v_G0 = gp.Variable(m, "v_G0", type="positive", description="initial glucose")
    v_k1 = gp.Variable(m, "v_k1", type="positive")
    v_k2 = gp.Variable(m, "v_k2", type="positive")
    v_k3 = gp.Variable(m, "v_k3", type="positive", description="1e5 k3")
    G = gp.Variable(m, "G", domain=n, description="glucose (mg/dL)")
    X = gp.Variable(m, "X", domain=n, description="1e2 times insulin in tissue fluid")
    ode = trapezoid(
        n,
        DT,
        {
            G: lambda i: -v_k1 * (G[i] - Gb) - X[i] / 100 * G[i],
            X: lambda i: v_k3 / 1000 * (I[i] - Ib) - v_k2 * X[i],
        },
    )
    initial = gp.Equation(m, "initial", definition=G["0"] == v_G0)
    X.fx["0"] = 0
    v_G0.l, v_k1.l, v_k2.l, v_k3.l = G0, k1, k2, k3 * 1e5
    v_k1.up = v_k2.up = 1
    G.l[n] = 100
    X.l[n] = 0.5

    error = gp.Sum(used, gp.math.sqr(G[used] - data[used]))
    model = gp.Model(m, "fit", equations=[*ode, initial], problem="NLP", sense="min", objective=error)
    model.solve(solver="CONOPT", options=gp.Options(time_limit=100))
    assert model.status == gp.ModelStatus.OptimalLocal, model.status
    return {
        "objective": model.objective_value,
        "G0": float(v_G0.toValue()),
        "k1": float(v_k1.toValue()),
        "k2": float(v_k2.toValue()),
        "k3": float(v_k3.toValue()) / 1e5,
    }


def solve():
    best = fit(G0=270, k1=0.02, k2=0.02, k3=1.5e-05)
    return {**best, "S_G": best["k1"], "S_I": best["k3"] / best["k2"]}


if __name__ == "__main__":
    print(solve())
