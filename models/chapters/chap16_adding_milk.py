"""When to add the milk to the coffee (chapters/chap16.ipynb).

Coffee, milk and the mixture follow the difference equation of chapter 15 with a step of one minute. The sweep
over the time of adding becomes a MIP: the mixtures for all 11 times are simulated in one equation system, and a
binary variable selects the time with the warmest result. The analytic cooling rate of the chapter is computed
from T(t) = T_env + (T_init - T_env) exp(-r t).
"""

import gamspy as gp


def best_mixing_time(r_coffee, r_milk):
    m = gp.Container()
    t = gp.Set(m, "t", records=range(31), description="minutes")
    a = gp.Set(m, "a", domain=t, records=range(0, 31, 3), description="times at which the milk can be added")
    T_env = gp.Parameter(m, "T_env", records=22)
    V_coffee = gp.Parameter(m, "V_coffee", records=300, description="volume (mL)")
    V_milk = gp.Parameter(m, "V_milk", records=50, description="volume (mL)")

    coffee = gp.Variable(m, "coffee", domain=t, description="temperature of the coffee")
    milk = gp.Variable(m, "milk", domain=t, description="temperature of the milk")
    mixture = gp.Variable(m, "mixture", domain=[t, t], description="temperature when mixed at the first index")
    add = gp.Variable(m, "add", type="binary", domain=t, description="1 if the milk is added at this time")
    final = gp.Variable(m, "final", description="final temperature for the selected time")

    s = gp.Alias(m, "s", t)
    cool_coffee = gp.Equation(m, "cool_coffee", domain=t)
    cool_milk = gp.Equation(m, "cool_milk", domain=t)
    mix = gp.Equation(m, "mix", domain=t)
    cool_mixture = gp.Equation(m, "cool_mixture", domain=[t, t])
    once = gp.Equation(m, "once")
    selected = gp.Equation(m, "selected", domain=t)
    cool_coffee[t].where[~t.last] = coffee[t.lead(1)] == coffee[t] - r_coffee * (coffee[t] - T_env)
    cool_milk[t].where[~t.last] = milk[t.lead(1)] == milk[t] - r_milk * (milk[t] - T_env)
    mix[t].where[a[t]] = (V_coffee + V_milk) * mixture[t, t] == V_coffee * coffee[t] + V_milk * milk[t]
    cool_mixture[s, t].where[a[s] & (gp.Ord(t) >= gp.Ord(s)) & ~t.last] = mixture[s, t.lead(1)] == mixture[
        s, t
    ] - r_coffee * (mixture[s, t] - T_env)
    once[...] = gp.Sum(a, add[a]) == 1
    selected[t].where[a[t]] = final <= mixture[t, "30"] + 100 * (1 - add[t])
    coffee.fx["0"] = 90
    milk.fx["0"] = 5

    timing = gp.Model(m, "timing", equations=m.getEquations(), problem="MIP", sense="max", objective=final)
    timing.solve(solver="CPLEX", options=gp.Options(relative_optimality_gap=0, threads=2))
    assert timing.status == gp.ModelStatus.OptimalGlobal, timing.status
    mixture, add = mixture.toDict(), add.toDict()
    times = range(0, 31, 3)
    return {
        "objective": timing.objective_value,
        "sweep": [mixture[str(k), "30"] for k in times],
        "best_time": sum(k * round(add[str(k)]) for k in times),
    }


def analytic_rate(T_init, T_final, t_end):
    """Solve the analytic cooling curve for the rate."""
    m = gp.Container()
    r = gp.Variable(m, "r", type="positive")
    curve = gp.Equation(m, "curve", definition=22 + (T_init - 22) * gp.math.exp(-r * t_end) == T_final)
    r.l = 0.05
    analysis = gp.Model(m, "analysis", equations=[curve], problem="CNS")
    analysis.solve(solver="CONOPT")
    assert analysis.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), analysis.status
    return float(r.toValue())


def solve():
    result = best_mixing_time(r_coffee=0.0115, r_milk=0.133)
    return {
        **result,
        "mix_first": result["sweep"][0],
        "mix_last": result["sweep"][-1],
        "r_coffee": analytic_rate(T_init=90, T_final=70, t_end=30),
    }


if __name__ == "__main__":
    print(solve())
