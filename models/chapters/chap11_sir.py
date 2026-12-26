"""SIR model of an epidemic in a class of 90 students (chapters/chap11.ipynb).

Difference equations with a step of one day over 14 weeks, as in the chapter.
"""

import gamspy as gp


def solve(contact_time=3, recovery_time=4):
    m = gp.Container()
    t = gp.Set(m, "t", records=range(7 * 14 + 1), description="days")
    beta = gp.Parameter(m, "beta", records=1 / contact_time, description="contact rate per day")
    gamma = gp.Parameter(m, "gamma", records=1 / recovery_time, description="recovery rate per day")

    s = gp.Variable(m, "s", domain=t, description="susceptible fraction")
    i = gp.Variable(m, "i", domain=t, description="infected fraction")
    r = gp.Variable(m, "r", domain=t, description="recovered fraction")
    infected = gp.Variable(m, "infected", domain=t, description="new infections")
    recovered = gp.Variable(m, "recovered", domain=t, description="new recoveries")

    infect = gp.Equation(m, "infect", domain=t)
    recover = gp.Equation(m, "recover", domain=t)
    step_s = gp.Equation(m, "step_s", domain=t)
    step_i = gp.Equation(m, "step_i", domain=t)
    step_r = gp.Equation(m, "step_r", domain=t)
    infect[t] = infected[t] == beta * i[t] * s[t]
    recover[t] = recovered[t] == gamma * i[t]
    step_s[t].where[~t.last] = s[t.lead(1)] == s[t] - infected[t]
    step_i[t].where[~t.last] = i[t.lead(1)] == i[t] + infected[t] - recovered[t]
    step_r[t].where[~t.last] = r[t.lead(1)] == r[t] + recovered[t]
    s.fx["0"] = 89 / 90
    i.fx["0"] = 1 / 90
    r.fx["0"] = 0

    sir = gp.Model(m, "sir", equations=m.getEquations(), problem="CNS")
    sir.solve(solver="CONOPT")
    assert sir.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), sir.status
    last = t.records["uni"].iloc[-1]
    final = {name: v.toDict()[last] for name, v in (("s", s), ("i", i), ("r", r))}
    return {**final, "total_infected": 89 / 90 - final["s"]}


if __name__ == "__main__":
    print(solve())
