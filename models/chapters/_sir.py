"""SIR simulations for a grid of contact rates and recovery rates, used by chapters 13 and 14."""

import gamspy as gp


def sweep(betas, gammas):
    """Return (total infected fraction, largest infected fraction), each as a list of rows by beta."""
    m = gp.Container()
    t = gp.Set(m, "t", records=range(7 * 14 + 1), description="days")
    b = gp.Set(m, "b", records=[f"b{k}" for k in range(len(betas))], description="contact rates")
    g = gp.Set(m, "g", records=[f"g{k}" for k in range(len(gammas))], description="recovery rates")
    beta = gp.Parameter(m, "beta", domain=b, records=[(f"b{k}", v) for k, v in enumerate(betas)])
    gamma = gp.Parameter(m, "gamma", domain=g, records=[(f"g{k}", v) for k, v in enumerate(gammas)])

    s = gp.Variable(m, "s", domain=[b, g, t], description="susceptible fraction")
    i = gp.Variable(m, "i", domain=[b, g, t], description="infected fraction")
    step_s = gp.Equation(m, "step_s", domain=[b, g, t])
    step_i = gp.Equation(m, "step_i", domain=[b, g, t])
    new = beta[b] * i[b, g, t] * s[b, g, t]
    step_s[b, g, t].where[~t.last] = s[b, g, t.lead(1)] == s[b, g, t] - new
    step_i[b, g, t].where[~t.last] = i[b, g, t.lead(1)] == i[b, g, t] + new - gamma[g] * i[b, g, t]
    s.fx[b, g, "0"] = 89 / 90
    i.fx[b, g, "0"] = 1 / 90

    model = gp.Model(m, "sweep", equations=[step_s, step_i], problem="CNS")
    model.solve(solver="CONOPT")
    assert model.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), model.status

    total = gp.Parameter(m, "total", domain=[b, g])
    peak = gp.Parameter(m, "peak", domain=[b, g])
    total[b, g] = s.l[b, g, "0"] - s.l[b, g, "98"]
    peak[b, g] = gp.Smax(t, i.l[b, g, t])
    total, peak = total.toDict(), peak.toDict()
    rows, columns = range(len(betas)), range(len(gammas))
    return tuple([[p[f"b{k}", f"g{j}"] for j in columns] for k in rows] for p in (total, peak))
