"""World population with constant birth and death rates (chapters/chap06.ipynb)."""

import gamspy as gp
from _data import world_population


def solve():
    m = gp.Container()
    data = world_population()
    t = gp.Set(m, "t", records=[year for year, _ in data], description="years")
    birth_rate = gp.Parameter(m, "birth_rate", records=25 / 1000)
    death_rate = gp.Parameter(m, "death_rate", records=7.7 / 1000)

    p = gp.Variable(m, "p", domain=t, description="population (billions)")
    births = gp.Variable(m, "births", domain=t)
    deaths = gp.Variable(m, "deaths", domain=t)
    birth = gp.Equation(m, "birth", domain=t)
    death = gp.Equation(m, "death", domain=t)
    step = gp.Equation(m, "step", domain=t)
    birth[t] = births[t] == birth_rate * p[t]
    death[t] = deaths[t] == death_rate * p[t]
    step[t].where[~t.last] = p[t.lead(1)] == p[t] + births[t] - deaths[t]
    p.fx["1950"] = data[0][1]

    population = gp.Model(m, "population", equations=m.getEquations(), problem="CNS")
    population.solve(solver="CONOPT")
    assert population.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), population.status
    p = p.toDict()
    return {"p_1980": p["1980"], "p_2016": p["2016"]}


if __name__ == "__main__":
    print(solve())
