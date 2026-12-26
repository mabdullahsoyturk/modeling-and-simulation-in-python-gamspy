"""Constant growth estimated from the data since 1970, exercise 1 (chapters/chap05.ipynb).

The growth is taken from the estimates of 1970 and 2016, but the simulation starts in 1950 as in the chapter.
The exercise suggests to add a constant to the starting value; here the constant is chosen by least squares
over the years from 1970 on.
"""

import gamspy as gp
from _data import world_population


def solve():
    m = gp.Container()
    data = world_population()
    t = gp.Set(m, "t", records=[year for year, _ in data], description="years")
    census = gp.Parameter(m, "census", domain=t, records=data, description="population (billions)")
    growth = gp.Parameter(m, "growth", description="annual growth since 1970")
    growth[...] = (census["2016"] - census["1970"]) / (2016 - 1970)

    p = gp.Variable(m, "p", domain=t, description="simulated population (billions)")
    offset = gp.Variable(m, "offset", description="constant added to the population of 1950")
    start = gp.Equation(m, "start")
    step = gp.Equation(m, "step", domain=t)
    start[...] = p["1950"] == census["1950"] + offset
    step[t].where[~t.last] = p[t.lead(1)] == p[t] + growth

    error = gp.Sum(t.where[t.val >= 1970], gp.math.sqr(p[t] - census[t]))
    fit = gp.Model(m, "fit", equations=m.getEquations(), problem="QCP", sense="min", objective=error)
    fit.solve(solver="CONOPT")
    assert fit.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal), fit.status
    return {
        "objective": fit.objective_value,
        "annual_growth": float(growth.toValue()),
        "offset": float(offset.toValue()),
    }


if __name__ == "__main__":
    print(solve())
