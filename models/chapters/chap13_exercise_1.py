"""Contact rate that infects 40% of the class, exercise 1 (chapters/chap13.ipynb).

The recovery time is 2 days. The contact rate is a free variable, determined by the final condition.
"""

import gamspy as gp


def solve():
    m = gp.Container()
    t = gp.Set(m, "t", records=range(7 * 14 + 1), description="days")
    gamma = gp.Parameter(m, "gamma", records=1 / 2, description="recovery rate per day")
    target = gp.Parameter(m, "target", records=0.4, description="fraction infected at some point")

    beta = gp.Variable(m, "beta", type="positive", description="contact rate per day")
    s = gp.Variable(m, "s", domain=t, description="susceptible fraction")
    i = gp.Variable(m, "i", domain=t, description="infected fraction")
    step_s = gp.Equation(m, "step_s", domain=t)
    step_i = gp.Equation(m, "step_i", domain=t)
    step_s[t].where[~t.last] = s[t.lead(1)] == s[t] - beta * i[t] * s[t]
    step_i[t].where[~t.last] = i[t.lead(1)] == i[t] + beta * i[t] * s[t] - gamma * i[t]
    s.fx["0"] = 89 / 90
    i.fx["0"] = 1 / 90
    s.fx["98"] = 89 / 90 - target
    beta.l = 0.6
    s.l[t] = 0.8
    i.l[t] = 0.01

    epidemic = gp.Model(m, "epidemic", equations=[step_s, step_i], problem="CNS")
    epidemic.solve(solver="CONOPT")
    assert epidemic.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), epidemic.status
    return {"beta": float(beta.toValue()), "time_between_contacts": 1 / float(beta.toValue())}


if __name__ == "__main__":
    print(solve())
