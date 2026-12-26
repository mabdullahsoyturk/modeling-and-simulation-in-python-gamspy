"""World population with constant annual growth (chapters/chap05.ipynb).

The growth is a variable; it is determined by the census estimates of 1950 and 2016 at the two ends of the
difference equation.
"""

import gamspy as gp
from _data import world_population


def solve():
    m = gp.Container()
    data = world_population()
    t = gp.Set(m, "t", records=[year for year, _ in data], description="years")
    census = gp.Parameter(m, "census", domain=t, records=data, description="population (billions)")

    p = gp.Variable(m, "p", domain=t, description="simulated population (billions)")
    growth = gp.Variable(m, "growth", description="annual growth (billions per year)")
    step = gp.Equation(m, "step", domain=t)
    step[t].where[~t.last] = p[t.lead(1)] == p[t] + growth
    p.fx[t].where[t.first | t.last] = census[t]

    population = gp.Model(m, "population", equations=m.getEquations(), problem="CNS")
    population.solve(solver="CONOPT")
    assert population.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), population.status
    p = p.toDict()
    return {"annual_growth": float(growth.toValue()), "p_1980": p["1980"], "p_2016": p["2016"]}


if __name__ == "__main__":
    print(solve())
