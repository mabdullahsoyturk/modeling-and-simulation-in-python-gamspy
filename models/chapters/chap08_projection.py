"""Projection of the world population to 2100 with the quadratic model (chapters/chap08.ipynb)."""

import gamspy as gp
from _data import world_population


def solve():
    m = gp.Container()
    t = gp.Set(m, "t", records=[str(year) for year in range(1950, 2101)], description="years")
    alpha = gp.Parameter(m, "alpha", records=25 / 1000)
    beta = gp.Parameter(m, "beta", records=-1.8 / 1000)

    p = gp.Variable(m, "p", domain=t, description="population (billions)")
    step = gp.Equation(m, "step", domain=t)
    step[t].where[~t.last] = p[t.lead(1)] == p[t] + alpha * p[t] + beta * gp.math.sqr(p[t])
    p_0 = world_population()[0][1]
    p.fx["1950"] = p_0
    p.l[t] = p_0

    projection = gp.Model(m, "projection", equations=[step], problem="CNS")
    projection.solve(solver="CONOPT")
    assert projection.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), projection.status
    p = p.toDict()
    return {"p_2050": p["2050"], "p_2100": p["2100"]}


if __name__ == "__main__":
    print(solve())
