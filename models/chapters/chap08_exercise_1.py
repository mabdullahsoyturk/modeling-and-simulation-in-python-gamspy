"""Projection with a linearly declining growth rate, exercise 1 (chapters/chap08.ipynb).

The growth rate is the line 0.02 - 0.00021 (t - 1970) of the notebook; the simulation runs from 1960 to 2100.
"""

import gamspy as gp
from _data import world_population


def solve():
    m = gp.Container()
    t = gp.Set(m, "t", records=[str(year) for year in range(1960, 2101)], description="years")
    alpha = gp.Parameter(m, "alpha", domain=t, description="net growth rate")
    alpha[t] = 0.02 - 0.00021 * (t.val - 1970)

    p = gp.Variable(m, "p", domain=t, description="population (billions)")
    step = gp.Equation(m, "step", domain=t)
    step[t].where[~t.last] = p[t.lead(1)] == p[t] * (1 + alpha[t])
    p.fx["1960"] = dict(world_population())["1960"]

    projection = gp.Model(m, "projection", equations=[step], problem="CNS")
    projection.solve(solver="CONOPT")
    assert projection.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), projection.status
    p = p.toDict()
    return {"p_2050": p["2050"], "p_2100": p["2100"], "peak_year": max(p, key=p.get)}


if __name__ == "__main__":
    print(solve())
