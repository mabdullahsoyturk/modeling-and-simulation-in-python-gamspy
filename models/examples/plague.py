"""Splitting a budget between vaccination and hand washing (examples/plague.ipynb).

Each dose protects one of 90 students; money that is not spent on vaccine pays for a hand-washing campaign that
reduces the contact rate by a logistic function of the spending. The notebook tries every number of doses. Here
the sweep is one equation system, and in addition the number of doses is an integer variable of a MINLP in which
the epidemic is the set of constraints. The problem has several local optima; SCIP solves it to global optimality.
"""

import gamspy as gp

BUDGET, STUDENTS = 1200, 90
BETA, GAMMA = 1 / 3, 1 / 4


def contact_rate(spending):
    """Contact rate after spending the given amount on hand washing."""
    return BETA * (1 - 0.2 / (1 + gp.math.exp(-0.01 * (spending - 500))))


def sweep(price):
    m = gp.Container()
    t = gp.Set(m, "t", records=range(7 * 14 + 1), description="days")
    d = gp.Set(m, "d", records=[f"d{k}" for k in range(BUDGET // price + 1)], description="number of doses")
    doses = gp.Ord(d) - 1
    beta = gp.Parameter(m, "beta", domain=d, description="contact rate")
    beta[d] = contact_rate(BUDGET - price * doses)

    s = gp.Variable(m, "s", domain=[d, t], description="susceptible fraction")
    i = gp.Variable(m, "i", domain=[d, t], description="infected fraction")
    step_s = gp.Equation(m, "step_s", domain=[d, t])
    step_i = gp.Equation(m, "step_i", domain=[d, t])
    new = beta[d] * i[d, t] * s[d, t]
    step_s[d, t].where[~t.last] = s[d, t.lead(1)] == s[d, t] - new
    step_i[d, t].where[~t.last] = i[d, t.lead(1)] == i[d, t] + new - GAMMA * i[d, t]
    s.fx[d, "0"] = 89 / 90 - doses / STUDENTS
    i.fx[d, "0"] = 1 / 90

    epidemics = gp.Model(m, "epidemics", equations=m.getEquations(), problem="CNS")
    epidemics.solve(solver="CONOPT")
    assert epidemics.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), epidemics.status
    s = s.toDict()
    return [s[label, "0"] - s[label, "98"] for label in d.records["uni"]]


def optimise(price):
    m = gp.Container()
    t = gp.Set(m, "t", records=range(7 * 14 + 1), description="days")
    doses = gp.Variable(m, "doses", type="integer", description="number of doses")
    beta = gp.Variable(m, "beta", description="contact rate")
    s = gp.Variable(m, "s", type="positive", domain=t, description="susceptible fraction")
    i = gp.Variable(m, "i", type="positive", domain=t, description="infected fraction")

    gp.Equation(m, "washing", definition=beta == contact_rate(BUDGET - price * doses))
    gp.Equation(m, "immune", definition=s["0"] == 89 / 90 - doses / STUDENTS)
    step_s = gp.Equation(m, "step_s", domain=t)
    step_i = gp.Equation(m, "step_i", domain=t)
    step_s[t].where[~t.last] = s[t.lead(1)] == s[t] - beta * i[t] * s[t]
    step_i[t].where[~t.last] = i[t.lead(1)] == i[t] + beta * i[t] * s[t] - GAMMA * i[t]
    i.fx["0"] = 1 / 90
    doses.up = BUDGET // price
    beta.l = 0.3
    s.l[t] = 0.8
    i.l[t] = 0.01

    campaign = gp.Model(
        m, "campaign", equations=m.getEquations(), problem="MINLP", sense="min", objective=s["0"] - s["98"]
    )
    campaign.solve(solver="SCIP", options=gp.Options(relative_optimality_gap=0, time_limit=60))
    assert campaign.status == gp.ModelStatus.OptimalGlobal, campaign.status
    return campaign.objective_value, round(float(doses.toValue()))


def solve(price=100):
    objective, doses = optimise(price)
    return {"objective": objective, "doses": doses, "total_infected": sweep(price)}


if __name__ == "__main__":
    print(solve())
