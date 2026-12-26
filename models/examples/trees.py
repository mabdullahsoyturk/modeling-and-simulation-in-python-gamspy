"""Growth curves of Douglas fir with a fractal dimension (examples/trees.ipynb).

The mass of a tree is h^D for height h; each year it grows by alpha h^2, in model 3 times (1 - h / K). Model 1 has
D = 3 and alpha = 7. For models 2 and 3 the parameters are fitted by least squares; the difference equations are
the constraints. The data are the heights for site index 65 in the notebook. Nonconvex problems, local optima.
"""

import gamspy as gp

YEARS = [2, 3, 4, 5, 6, 8, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70]
SITE_65 = [
    *(1.4, 1.56, 2.01, 2.76, 3.79, 6.64, 10.44, 23.26, 37.65, 51.66),
    *(65.00, 77.50, 89.07, 99.66, 109.28, 117.96, 125.74, 132.68, 138.84),
]


def grow(alpha, dim, capacity=None, fit=False):
    """Simulate the growth with the given parameters, or fit them starting from the given values."""
    m = gp.Container()
    t = gp.Set(m, "t", records=range(2, 71), description="age (years)")
    data = gp.Parameter(m, "data", domain=t, records=list(zip(YEARS, SITE_65)), description="height (feet)")

    a = gp.Variable(m, "a", description="alpha")
    D = gp.Variable(m, "D", description="fractal dimension")
    K = gp.Variable(m, "K", description="limit of the height (feet)")
    h = gp.Variable(m, "h", domain=t, description="simulated height (feet)")
    limit = 1 if capacity is None else 1 - h[t] / K
    step = gp.Equation(m, "step", domain=t)
    step[t].where[~t.last] = gp.math.exp(D * gp.math.log(h[t.lead(1)])) == (
        gp.math.exp(D * gp.math.log(h[t])) + a * gp.math.sqr(h[t]) * limit
    )
    h.lo[t] = 1
    h.l[t] = 1.4 + 2 * (t.val - 2)
    h.fx["2"] = SITE_65[0]
    a.fx, D.fx, K.fx = alpha, dim, capacity or 1

    simulation = gp.Model(m, "simulation", equations=[step], problem="CNS")
    simulation.solve(solver="CONOPT")
    assert simulation.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), simulation.status

    objective = None
    if fit:
        a.lo, a.up = 0, 100
        D.lo, D.up = 1, 5
        if capacity is not None:
            K.lo, K.up = 140, 1000
        error = gp.Sum(t.where[data[t]], gp.math.sqr(h[t] - data[t]))
        model = gp.Model(m, "fit", equations=[step], problem="NLP", sense="min", objective=error)
        model.solve(solver="CONOPT", options=gp.Options(time_limit=100))
        assert model.status == gp.ModelStatus.OptimalLocal, model.status
        objective = model.objective_value
    height = h.toDict()
    errors = [abs(height[str(year)] - value) for year, value in zip(YEARS, SITE_65)]
    parameters = [float(a.toValue()), float(D.toValue())] + ([] if capacity is None else [float(K.toValue())])
    return {"params": parameters, "objective": objective, "mean_abs_error": sum(errors) / len(errors)}


def solve():
    return {
        "model_1": grow(alpha=7, dim=3),
        "model_2": grow(alpha=7, dim=2.5, fit=True),
        "model_3": grow(alpha=2.0, dim=2.5, capacity=150, fit=True),
    }


if __name__ == "__main__":
    print(solve())
