"""Effect of immunisation before the epidemic, for 21 immunised fractions (chapters/chap12.ipynb).

All simulations of the sweep are one equation system indexed by the immunised fraction. Immunised students
start in the recovered compartment, which does not influence the other two and is left out here. The initial
number of susceptibles is negative for a fraction of 1, as in the notebook.
"""

import gamspy as gp


def solve():
    m = gp.Container()
    t = gp.Set(m, "t", records=range(7 * 14 + 1), description="days")
    f = gp.Set(m, "f", records=[f"f{k}" for k in range(21)], description="immunised fractions 0, 0.05, ..., 1")
    fraction = gp.Parameter(m, "fraction", domain=f)
    fraction[f] = (gp.Ord(f) - 1) / 20
    beta = gp.Parameter(m, "beta", records=1 / 3)
    gamma = gp.Parameter(m, "gamma", records=1 / 4)

    s = gp.Variable(m, "s", domain=[f, t], description="susceptible fraction")
    i = gp.Variable(m, "i", domain=[f, t], description="infected fraction")
    step_s = gp.Equation(m, "step_s", domain=[f, t])
    step_i = gp.Equation(m, "step_i", domain=[f, t])
    step_s[f, t].where[~t.last] = s[f, t.lead(1)] == s[f, t] - beta * i[f, t] * s[f, t]
    step_i[f, t].where[~t.last] = i[f, t.lead(1)] == i[f, t] + beta * i[f, t] * s[f, t] - gamma * i[f, t]
    s.fx[f, "0"] = 89 / 90 - fraction[f]
    i.fx[f, "0"] = 1 / 90

    sweep = gp.Model(m, "sweep", equations=m.getEquations(), problem="CNS")
    sweep.solve(solver="CONOPT")
    assert sweep.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), sweep.status
    s = s.toDict()
    return {"total_infected": [s[f"f{k}", "0"] - s[f"f{k}", "98"] for k in range(21)]}


if __name__ == "__main__":
    print(solve())
