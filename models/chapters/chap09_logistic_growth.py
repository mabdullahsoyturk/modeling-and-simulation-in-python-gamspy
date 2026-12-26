"""Logistic differential equation, solved by discretisation (chapters/chap09.ipynb).

The chapter solves dp/dt = r p (1 - p / K) analytically with SymPy. Here the same equation is discretised with
the trapezoidal rule and a step of a quarter year, using the parameters of chapter 7.
"""

import gamspy as gp
from _data import world_population

STEPS_PER_YEAR = 4


def solve():
    m = gp.Container()
    n = gp.Set(m, "n", records=range(150 * STEPS_PER_YEAR + 1), description="time grid, 1950 to 2100")
    h = gp.Parameter(m, "h", records=1 / STEPS_PER_YEAR, description="step (years)")
    r = gp.Parameter(m, "r", records=0.025)
    K = gp.Parameter(m, "K", records=0.025 / 0.0018)

    p = gp.Variable(m, "p", domain=n, description="population (billions)")

    def slope(i):
        return r * p[i] * (1 - p[i] / K)

    step = gp.Equation(m, "step", domain=n)
    step[n].where[~n.last] = p[n.lead(1)] == p[n] + h / 2 * (slope(n) + slope(n.lead(1)))
    p_0 = world_population()[0][1]
    p.fx["0"] = p_0
    p.l[n] = p_0

    logistic = gp.Model(m, "logistic", equations=[step], problem="CNS")
    logistic.solve(solver="CONOPT")
    assert logistic.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), logistic.status
    p = p.toDict()
    return {f"p_{year}": p[str((year - 1950) * STEPS_PER_YEAR)] for year in (1980, 2016, 2100)}


if __name__ == "__main__":
    print(solve())
