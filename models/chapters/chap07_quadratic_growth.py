"""World population with quadratic (logistic) growth and its equilibrium (chapters/chap07.ipynb)."""

import gamspy as gp
from _data import world_population


def solve():
    m = gp.Container()
    data = world_population()
    t = gp.Set(m, "t", records=[year for year, _ in data], description="years")
    alpha = gp.Parameter(m, "alpha", records=25 / 1000)
    beta = gp.Parameter(m, "beta", records=-1.8 / 1000)

    p = gp.Variable(m, "p", domain=t, description="population (billions)")
    step = gp.Equation(m, "step", domain=t)
    step[t].where[~t.last] = p[t.lead(1)] == p[t] + alpha * p[t] + beta * gp.math.sqr(p[t])
    p.fx["1950"] = data[0][1]
    p.l[t] = data[0][1]

    # population at which the net growth is zero; the positive root is the carrying capacity
    capacity = gp.Variable(m, "capacity", type="positive")
    equilibrium = gp.Equation(m, "equilibrium", definition=alpha * capacity + beta * gp.math.sqr(capacity) == 0)
    capacity.lo = 1
    capacity.l = 10

    population = gp.Model(m, "population", equations=[step, equilibrium], problem="CNS")
    population.solve(solver="CONOPT")
    assert population.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), population.status
    p = p.toDict()
    return {"p_1980": p["1980"], "p_2016": p["2016"], "equilibrium": float(capacity.toValue())}


if __name__ == "__main__":
    print(solve())
