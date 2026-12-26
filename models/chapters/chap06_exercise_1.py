"""Growth rates before and after 1980 fitted to the census estimates, exercise 1 (chapters/chap06.ipynb).

The exercise asks to adjust the two rates by hand; here they minimise the sum of squared errors.
"""

import gamspy as gp
from _data import world_population


def solve():
    m = gp.Container()
    data = world_population()
    t = gp.Set(m, "t", records=[year for year, _ in data], description="years")
    census = gp.Parameter(m, "census", domain=t, records=data, description="population (billions)")

    p = gp.Variable(m, "p", domain=t, description="population (billions)")
    alpha1 = gp.Variable(m, "alpha1", description="growth rate before 1980")
    alpha2 = gp.Variable(m, "alpha2", description="growth rate from 1980 on")
    before = gp.Equation(m, "before", domain=t)
    after = gp.Equation(m, "after", domain=t)
    before[t].where[t.val < 1980] = p[t.lead(1)] == p[t] * (1 + alpha1)
    after[t].where[(t.val >= 1980) & ~t.last] = p[t.lead(1)] == p[t] * (1 + alpha2)
    p.fx["1950"] = census["1950"]
    p.l[t] = census[t]
    alpha1.l = alpha2.l = 0.018

    error = gp.Sum(t, gp.math.sqr(p[t] - census[t]))
    fit = gp.Model(m, "fit", equations=m.getEquations(), problem="NLP", sense="min", objective=error)
    fit.solve(solver="CONOPT")
    assert fit.status in (gp.ModelStatus.OptimalLocal, gp.ModelStatus.OptimalGlobal), fit.status
    return {"objective": fit.objective_value, "alpha1": float(alpha1.toValue()), "alpha2": float(alpha2.toValue())}


if __name__ == "__main__":
    print(solve())
